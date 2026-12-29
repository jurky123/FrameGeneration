// One complete target query with a region invisible at both endpoints.
#include "framegen.cuh"
#include <cstdio>
#include <cstdlib>
#include <vector>

static void check(cudaError_t e) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

template <typename T> T *allocate(size_t count) {
    T *p;
    check(cudaMalloc(&p, count * sizeof(T)));
    return p;
}

int main() {
    constexpr int w = 1920, h = 1080, n = w * h, low = 1280 * 720;
    const fg::Projection identity{{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0}, 0, 0};
    cudaArray_t arrays[2];
    fg::Endpoint keys[2]{};
    for (int i = 0; i < 2; i++) {
        auto desc = cudaCreateChannelDesc<float4>();
        check(cudaMallocArray(&arrays[i], &desc, w, h));
        std::vector<float4> texels(n, make_float4(1 - i, 0, i, 1));
        size_t pitch = w * sizeof(float4);
        check(cudaMemcpy2DToArray(arrays[i], 0, 0, texels.data(), pitch, pitch, h,
                                  cudaMemcpyHostToDevice));
        cudaResourceDesc resource{};
        resource.resType = cudaResourceTypeArray;
        resource.res.array.array = arrays[i];
        cudaTextureDesc sampler{};
        sampler.filterMode = cudaFilterModeLinear;
        sampler.addressMode[0] = sampler.addressMode[1] = cudaAddressModeClamp;
        check(cudaCreateTextureObject(&keys[i].color, &resource, &sampler, nullptr));
        keys[i].fromTarget = identity;
    }

    // Both endpoints see red/blue surfaces at 100. A previously visible
    // green surface at 200 is revealed across the right half of the target.
    auto endpoint = allocate<__half>(4 * n);
    auto target = allocate<__half>(4 * n);
    std::vector<__half> z(4 * n, __float2half(100.f));
    check(cudaMemcpy(endpoint, z.data(), 4 * n * sizeof(__half), cudaMemcpyHostToDevice));
    keys[0].depth = keys[1].depth = endpoint;
    for (int i = 0; i < n; i++)
        if (i % w >= w / 2)
            for (int k = 0; k < 4; k++)
                z[4 * i + k] = __float2half(200.f);
    check(cudaMemcpy(target, z.data(), 4 * n * sizeof(__half), cudaMemcpyHostToDevice));

    std::vector<ushort4> green(low, make_ushort4(0, 0x3c00, 0, 0));
    std::vector<float> depth(low, 10.f / 200);
    auto color = allocate<ushort4>(low);
    auto reversed = allocate<float>(low);
    auto record = allocate<ushort4>(low);
    check(cudaMemcpy(color, green.data(), low * sizeof(ushort4), cudaMemcpyHostToDevice));
    check(cudaMemcpy(reversed, depth.data(), low * sizeof(float), cudaMemcpyHostToDevice));
    check(fg::snapshot(color, reversed, record, nullptr));
    fg::Archive history{};
    history.size = 1;
    history.color[0] = record;
    history.mat[0] = identity;

    auto ids = allocate<unsigned>(n);
    check(cudaMemset(ids, 0, n * sizeof(unsigned)));
    auto rgb = allocate<uchar4>(n);
    auto temp = allocate<uchar4>(n);
    auto output = allocate<uchar4>(n);
    bool valid = true;
    for (float phase : {.25f, .5f, .75f}) {
        check(fg::interpolate(keys[0], keys[1], target, phase, history, rgb, nullptr));
        check(fg::antialias(rgb, ids, temp, output, nullptr));
        uchar4 a, b;
        check(cudaMemcpy(&a, output + n / 2 + w / 4, sizeof(a), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(&b, output + n / 2 + 3 * w / 4, sizeof(b), cudaMemcpyDeviceToHost));
        valid &= a.x > 0 && a.y == 0 && a.z > 0 && b.x == 0 && b.y > 0 && b.z == 0;
        valid &= phase < .5f ? a.x > a.z : (phase > .5f ? a.x < a.z : a.x == a.z);
        std::printf("%.2f  visible %d %d %d  recovered %d %d %d\n", phase, a.x, a.y, a.z, b.x,
                    b.y, b.z);
    }
    for (int i = 0; i < 2; i++) {
        check(cudaDestroyTextureObject(keys[i].color));
        check(cudaFreeArray(arrays[i]));
    }
    check(cudaFree(endpoint));
    check(cudaFree(target));
    check(cudaFree(color));
    check(cudaFree(reversed));
    check(cudaFree(record));
    check(cudaFree(ids));
    check(cudaFree(rgb));
    check(cudaFree(temp));
    check(cudaFree(output));
    return valid ? 0 : 1;
}
