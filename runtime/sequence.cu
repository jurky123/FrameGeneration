#include "framegen.cuh"
#include <algorithm>
#include <cstdio>
using namespace fg;
namespace {
constexpr int W = 1920, H = 1080, P = W * H, N = 1280 * 720;
struct Key {
    float4 *rgb;
    cudaTextureObject_t tex, map, exposure;
};
struct Sequence {
    Key key[2];
    ushort4 *slots[8];
    uchar4 *raw, *scratch;
    unsigned char *visibility;
    uchar4 *display;
    ushort4 *base;
    int step;
} state;
#define CHECK(x)                                                                                      \
    do {                                                                                              \
        auto e = (x);                                                                                 \
        if (e != cudaSuccess) {                                                                       \
            fprintf(stderr, "%d %s %s\n", __LINE__, #x, cudaGetErrorString(e));                       \
            return int(e);                                                                            \
        }                                                                                             \
    } while (0)
// Public fallback for a build without trained SR parameters. Preserve the
// neural endpoint ABI, including linear radiance and the pre-AA history.
__global__ void temporal(const ushort4 *base, const float *depth, float2 jitter, Endpoint prev,
                         float4 *dst, bool reset) {
    int x = blockIdx.x * 32 + threadIdx.x, y = blockIdx.y * 8 + threadIdx.y;
    float a = (x + .5f) * (2.f / 3) - .5f - jitter.x, b = (y + .5f) * (2.f / 3) - .5f - jitter.y;
    int u = __float2int_rd(a), v = __float2int_rd(b);
    int center = min(1279, max(0, int(a + .5f))) + 1280 * min(719, max(0, int(b + .5f)));
    float z = fminf(65504.f, 10.f / depth[center]);
    float3 sum = {};
    float weight = 0;
    for (int k = 0; k < 4; k++) {
        int i = u + (k & 1), j = v + (k >> 1), t = min(1279, max(0, i)) + 1280 * min(719, max(0, j));
        float d = fminf(65504.f, 10.f / depth[t]);
        float w = (1 - fabsf(a - i)) * (1 - fabsf(b - j)) *
                  (fabsf(d - z) < fmaxf(.5f, .012f * z) ? 1.f : .10f);
        ushort4 c = base[t];
        sum.x += w * float(__ushort_as_half(c.x));
        sum.y += w * float(__ushort_as_half(c.y));
        sum.z += w * float(__ushort_as_half(c.z));
        weight += w;
    }
    float4 c = make_float4(sum.x / weight, sum.y / weight, sum.z / weight, 1);
    float i, j, q;
    if (!reset && prev.fromTarget.project(x, y, z, i, j, q)) {
        int t = min(1919, int(i + .5f)) + 1920 * min(1079, int(j + .5f));
        float diff = 1e8f;
        for (int k = 0; k < 4; k++)
            diff = fminf(diff, fabsf(float(prev.depth[4 * t + k]) - q));
        if (diff < fmaxf(.5f, .012f * q)) {
            float4 h = tex2D<float4>(prev.color, i + .5f, j + .5f);
            float blend = fminf(.8f, h.w / (1 + h.w));
            c = make_float4(c.x + blend * (h.x - c.x), c.y + blend * (h.y - c.y),
                            c.z + blend * (h.z - c.z), h.w + 1);
        }
    }
    dst[y * W + x] = c;
}
__device__ unsigned char show(float x) {
    x = fmaxf(x, 0);
    return __float2uint_rn(255 * powf(x / (1 + x), .45f));
}
__global__ void tone(const float4 *image, uchar4 *rgba) {
    int p = blockIdx.x * 256 + threadIdx.x;
    float4 c = image[p];
    rgba[p] = make_uchar4(show(c.x), show(c.y), show(c.z), 255);
}
} // namespace
#define API extern "C" __declspec(dllexport) int
API startSequence(unsigned char *geo, uchar4 *display, ushort4 *input) {
    state = {};
    state.visibility = geo;
    state.display = display;
    state.base = input;
    for (auto &k : state.key) {
        CHECK(cudaMalloc(&k.rgb, P * sizeof(float4)));
        cudaResourceDesc r{};
        r.resType = cudaResourceTypePitch2D;
        auto &t = r.res.pitch2D;
        t.devPtr = k.rgb;
        t.desc = cudaCreateChannelDesc<float4>();
        t.width = W;
        t.height = H;
        t.pitchInBytes = W * sizeof(float4);
        cudaTextureDesc desc{};
        desc.filterMode = cudaFilterModeLinear;
        desc.addressMode[0] = desc.addressMode[1] = cudaAddressModeClamp;
        CHECK(cudaCreateTextureObject(&k.tex, &r, &desc, nullptr));
    }
    for (auto &sl : state.slots)
        CHECK(cudaMalloc(&sl, N * sizeof(ushort4)));
    CHECK(cudaMalloc(&state.raw, P * 4));
    CHECK(cudaMalloc(&state.scratch, P * 4));
    return 0;
}
// Two persistent encoded maps are shared between temporal SR and H6.
// Reuse each map only after its last interval has been generated.
API bindMap(int slot, void *data, cudaTextureObject_t ev) {
    auto &k = state.key[slot];
    cudaResourceDesc r{};
    r.resType = cudaResourceTypePitch2D;
    auto &t = r.res.pitch2D;
    t.devPtr = data;
    t.desc = cudaCreateChannelDesc(16, 16, 16, 16, cudaChannelFormatKindFloat);
    t.width = 2880;
    t.height = 1620;
    t.pitchInBytes = 2880 * 8;
    cudaTextureDesc desc{};
    desc.filterMode = cudaFilterModeLinear;
    desc.addressMode[0] = desc.addressMode[1] = cudaAddressModeClamp;
    CHECK(cudaCreateTextureObject(&k.map, &r, &desc, nullptr));
    k.exposure = ev;
    return 0;
}
// Each phase supplies target->left, target->right and six older transforms.
// externalSR may contain a caller-owned float4 image, always on the same stream.
API reconstruct(int multiple, const Projection *matrices, const float *jitter,
                const float4 *externalSR, cudaStream_t stream) {
    int j = state.step, r = j % 2, l = r ^ 1;
    auto depth = [](int slot) { return (const __half *)(state.visibility + 8 * P * slot); };
    auto base = state.base;
    auto z = (const float *)(base + N);
    auto curr = state.key[r];
    auto prev = state.key[l];
    if (!externalSR)
        temporal<<<dim3(60, 135), dim3(32, 8), 0, stream>>>(base, z, make_float2(jitter[0], jitter[1]),
                                                            {prev.tex, depth(l), matrices[24]},
                                                            curr.rgb, !j);
    CHECK(snapshot(base, z, state.slots[j % 8], stream));
    for (int i = j ? 4 / multiple - 1 : 3; i < 4; i += 4 / multiple) {
        const auto *m = matrices + 8 * i;
        if (i == 3)
            tone<<<P / 256, 256, 0, stream>>>(externalSR ? externalSR : curr.rgb, state.raw);
        else {
            Archive h{};
            h.size = std::min(6, j - 1);
            for (int n = 0; n < h.size; n++) {
                h.color[n] = state.slots[(j - 2 - n) % 8];
                h.mat[n] = m[n + 2];
            }
            CHECK(interpolate({prev.map ? prev.map : prev.tex, depth(l), m[0], prev.exposure},
                              {curr.map ? curr.map : curr.tex, depth(r), m[1], curr.exposure},
                              depth(2 + i), (i + 1) * .25f, h, state.raw, stream));
        }
        auto ids = (const unsigned *)(state.visibility + (40 + 4 * i) * P);
        CHECK(antialias(state.raw, ids, state.scratch, state.display + i * P, stream));
    }
    ++state.step;
    return 0;
}
API readFrame(int phase, void *dst) {
    CHECK(cudaMemcpy(dst, state.display + phase * P, 4 * P, cudaMemcpyDeviceToHost));
    return 0;
}
API stopSequence() {
    for (auto k : state.key) {
        if (k.map)
            CHECK(cudaDestroyTextureObject(k.map));
        CHECK(cudaDestroyTextureObject(k.tex));
        CHECK(cudaFree(k.rgb));
    }
    for (auto sl : state.slots)
        CHECK(cudaFree(sl));
    CHECK(cudaFree(state.raw));
    CHECK(cudaFree(state.scratch));
    return 0;
}
