#include "framegen.cuh"

namespace fg {
namespace {
constexpr int W = 1920, H = 1080;
#define FN __device__ __forceinline__
FN float sat(float a) { return fmaxf(0, fminf(1, a)); }
FN float sq(float t) { return t * t; }
FN float dx(int s) { return s == 0 ? -.125f : s == 1 ? .375f : s == 2 ? -.375f : .125f; }
FN float dy(int s) { return s == 0 ? -.375f : s == 1 ? -.125f : s == 2 ? .125f : .375f; }
struct RGB {
    float r, g, b;
    FN RGB operator*(float a) const { return {a * r, a * g, a * b}; }
    FN RGB operator+(RGB u) const { return {r + u.r, g + u.g, b + u.b}; }
    FN RGB operator-(RGB u) const { return {r - u.r, g - u.g, b - u.b}; }
    FN void operator+=(RGB u) { *this = *this + u; }
    FN float y() const { return .25f * (r + 2 * g + b); }
};

// Reproject a surface point into a linear-light endpoint texture.
struct Query {
    RGB signal;
    float weight;
};

FN Query query(const Endpoint &key, float x, float y, float z) {
    float u = x, v = y, q = z;
    bool valid = key.fromTarget.project(x, y, z, u, v, q);
    u = fminf(W - .5f, fmaxf(-.5f, u));
    v = fminf(H - .5f, fmaxf(-.5f, v));
    int i = min(W - 1, int(u + .5f)), j = min(H - 1, int(v + .5f));
    float delta = 1.e10f;
#pragma unroll
    for (int k = 0; k < 4; k++)
        delta = fminf(delta, fabsf(float(key.depth[(i + j * W) * 4 + k]) - q));
    float scale = key.exposure ? 1.5f : 1.f;
    float4 c = tex2D<float4>(key.color, (u + .5f) * scale, (v + .5f) * scale);
    if (key.exposure) {
        float k = .01f / tex2D<float>(key.exposure, 0, 0);
        c.x = fmaxf(0, exp2f(c.x * 9.22757804f) - 1) * k;
        c.y = fmaxf(0, exp2f(c.y * 9.22757804f) - 1) * k;
        c.z = fmaxf(0, exp2f(c.z * 9.22757804f) - 1) * k;
    }
    return {{c.x, c.y, c.z}, valid && delta <= fmaxf(.5f, .012f * q) ? 1.f : 0.f};
}

FN RGB blend(Query a, Query b, float t) {
    float weight = a.weight == b.weight ? t : b.weight;
    return a.signal * (1 - weight) + b.signal * weight;
}
FN unsigned char show(float x) {
    x = fmaxf(0, x);
    return (unsigned char)nearbyintf(255 * powf(x / (1 + x), .45f));
}

__global__ void copydata(const ushort4 *rgb, const float *depth, ushort4 *out) {
    int p = blockIdx.x * 256 + threadIdx.x;
    ushort4 c = rgb[p];
    c.w = __half_as_ushort(__float2half_rn(fminf(65504, __fdiv_rn(10.f, depth[p]))));
    out[p] = c;
}
__device__ inline RGB restore(const Archive &h, int n, float x, float y, float z, RGB fallback) {
    for (int j = 0; j < n; j++) {
        float u, v, q;
        Projection m = h.mat[j];
        if (!m.project(x, y, z, u, v, q))
            continue;
        float a = (u + .5f) * (2.f / 3) - .5f - m.jx, b = (v + .5f) * (2.f / 3) - .5f - m.jy;
        int ax = __float2int_rd(a), by = __float2int_rd(b);
        RGB sum = {};
        float den = 0;
#pragma unroll
        for (int t = 0; t < 4; t++) {
            int ix = ax + (t & 1), iy = by + (t >> 1);
            if (unsigned(ix) >= 1280 || unsigned(iy) >= 720)
                continue;
            ushort4 c = h.color[j][iy * 1280 + ix];
            if (fabsf(float(__ushort_as_half(c.w)) - q) > fmaxf(.5f, .012f * q))
                continue;
            float wt = (1 - fabsf(a - ix)) * (1 - fabsf(b - iy));
            sum += RGB{float(__ushort_as_half(c.x)), float(__ushort_as_half(c.y)),
                       float(__ushort_as_half(c.z))} *
                   wt;
            den += wt;
        }
        if (den > .15f)
            return sum * (1.f / den);
    }
    return fallback;
}
// Query four subsamples only on depth discontinuities.
__global__ void generate(Endpoint leftKey, Endpoint rightKey, const __half *target, float phase,
                         Archive h, uchar4 *output) {
    int x = blockIdx.x * 32 + threadIdx.x, y = blockIdx.y * 8 + threadIdx.y, p = x + y * W;
    float d[4];
    float lo = 65504, hi = 0;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        d[j] = float(target[4 * p + j]);
        lo = fminf(lo, d[j]);
        hi = fmaxf(hi, d[j]);
    }
    bool edge = hi - lo > fmaxf(.5f, .012f * lo);
    int count = edge ? 4 : 1;
    RGB out = {};
    for (int j = 0; j < count; j++) {
        float u = edge ? x + dx(j) : x, v = edge ? y + dy(j) : y,
              z = edge ? d[j] : (d[0] + d[1] + d[2] + d[3]) * .25f;
        auto left = query(leftKey, u, v, z), right = query(rightKey, u, v, z);
        RGB c = blend(left, right, phase);
        if (left.weight + right.weight == 0 && h.size > 0)
            c = restore(h, h.size, u, v, z, c);
        out += c;
    }
    out = out * (edge ? .25f : 1.f);
    output[p] = make_uchar4(show(out.r), show(out.g), show(out.b), 255);
}
// Fit a local silhouette using all four 8-bit labels per pixel.
template <class I> FN RGB getp(I im, int j) {
    auto a = im[j];
    return {float(a.x), float(a.y), float(a.z)};
}
template <class I> FN RGB cubic(I im, int j, int s, float shift) {
    int t = __float2int_rd(shift);
    float u = shift - t;
    j += t * s;
    RGB b = getp(im, j), c = getp(im, j + s);
    RGB g = (b * 2 - c - getp(im, j - s)) * (1 - u) + (c * 2 - b - getp(im, j + 2 * s)) * u;
    return b * (1 - u) + c * u + g * (.5f * u * (1 - u));
}
FN unsigned char bytec(float a) { return (unsigned char)nearbyintf(fmaxf(0, fminf(255, a))); }

FN float rad(float x) {
    float p = powf(sat(x / 255), 1 / .45f);
    return p / fmaxf(.005f, 1 - p);
}
FN float film(float z) { return 255 * powf(sat(z / (z + 1)), .45f); }
FN float combine(float a, float b, float f) { return film(rad(a) * f + rad(b) * (1 - f)); }
__global__ void lines(const uchar4 *im, const unsigned *id, uchar4 *out) {
    int x = blockIdx.x * 32 + threadIdx.x, y = blockIdx.y * 8 + threadIdx.y, p = x + y * W;
    out[p] = im[p];
    if (x < 6 || x >= W - 6 || y < 6 || y >= H - 6)
        return;
    RGB c = getp(im, p);
    float lx = (getp(im, p + 1) - getp(im, p - 1)).y() * .5f,
          ly = (getp(im, p + W) - getp(im, p - W)).y() * .5f;
    float power = lx * lx + ly * ly;
    if (power < 121)
        return;
    bool vertical = fabsf(lx) > fabsf(ly);
    int dn = vertical ? 1 : W, dt = 1 + W - dn;
    unsigned a = id[p - 3 * dn] & 255, b = id[p + 3 * dn] & 255;
    a *= 0x01010101u;
    b *= 0x01010101u;
    if (a == b)
        return;
    float m = 0, k = 0, sum2 = 0;
    int other = 0;
#pragma unroll
    for (int i = -2; i <= 2; i++) {
        int n = 0;
#pragma unroll
        for (int j = -3; j <= 3; j++) {
            unsigned q = id[p + i * dt + j * dn];
            unsigned l = __vcmpeq4(q, a);
            n += __popc(l);
            other |= ~(l | __vcmpeq4(q, b));
        }
        float h = .03125f * n - 3.5f;
        m += h;
        k += i * h;
        sum2 += h * h;
    }
    m *= .2f;
    k *= .1f;
    if (other || fabsf(m) > 1.15f || fabsf(k) > 1 || sum2 - 5 * m * m - 10 * k * k > .16f)
        return;
    float normal = vertical ? lx : ly, side = vertical ? ly : lx;
    if (sq(normal - k * side) < .90f * power * (1 + k * k))
        return;
    RGB l = getp(im, p - 2 * dn), r = getp(im, p + 2 * dn);
    float contrast = fabsf((l - r).y());
    if (contrast < 44)
        return;
    float amp = sat(2 - 22 * rsqrtf(power));
    RGB v = c;
    {
        float sl = k;
        RGB sum = c;
        float w = 1;
#pragma unroll
        for (int j = 1; j <= 3; j++) {
            RGB u = cubic(im, p + j * dt, dn, j * sl), t = cubic(im, p - j * dt, dn, -j * sl);
            float h = sat(2 - .9f * (fabsf((u - t).y()) + .35f * fabsf((u + t - c * 2).y())) *
                                  rsqrtf(power));
            sum = sum + (u + t) * h;
            w += 2 * h;
        }
        v = sum * (1 / w);
    }
    {
        RGB tangent = v;
        // Box coverage of a fitted half-plane, reconstructed in linear light.
        float d = fabsf(k), u = fabsf(m), t = fmaxf(0, .5f * (1 + d) - u);
        float f = u <= .5f * (1 - d) ? .5f - u : .5f * t * t / fmaxf(d, 1.e-6f);
        if (m > 0)
            f = 1 - f;
        v = {combine(l.r, r.r, f), combine(l.g, r.g, f), combine(l.b, r.b, f)};
        float mixwt = .5f * sat(2 - 3 *
                                        (fabsf((getp(im, p - 3 * dn) - l).y()) +
                                         fabsf((getp(im, p + 3 * dn) - r).y())) /
                                        contrast);
        v = (tangent + c + (v - c) * mixwt) * .5f;
    }
    RGB y0 = c + (v - c) * amp;
    out[p] = make_uchar4(bytec(y0.r), bytec(y0.g), bytec(y0.b), 255);
}

template <class I> FN RGB linearTap(I im, int j, int s, float shift) {
    int t = __float2int_rd(shift);
    float u = shift - t;
    j += t * s;
    RGB b = getp(im, j), c = getp(im, j + s);
    return b * (1 - u) + c * u;
}
template <int radius, int pct> __global__ void smooth(const uchar4 *im, uchar4 *out) {
    int x = blockIdx.x * 32 + threadIdx.x, y = blockIdx.y * 8 + threadIdx.y, p = x + y * W;
    uchar4 center = im[p];
    if (x < 4 || x >= W - 4 || y < 4 || y >= H - 4) {
        out[p] = center;
        return;
    }
    float nw = getp(im, p - W - 1).y(), ne = getp(im, p - W + 1).y(), sw = getp(im, p + W - 1).y(),
          se = getp(im, p + W + 1).y();
    float gx = .125f * (ne - nw + se - sw + 2 * (getp(im, p + 1).y() - getp(im, p - 1).y()));
    float gy = .125f * (sw - nw + se - ne + 2 * (getp(im, p + W).y() - getp(im, p - W).y()));
    float power = gx * gx + gy * gy;
    if (power <= 36) {
        out[p] = center;
        return;
    }
    bool horiz = fabsf(gx) > fabsf(gy);
    int dn = horiz ? 1 : W, dt = W + 1 - dn;
    float k = -(horiz ? gy : gx) / (horiz ? gx : gy);
    RGB c = getp(im, p), sum = {0, 0, 0};
    float w = 1;
#pragma unroll
    for (int j = 1; j <= radius; j++) {
        RGB u = linearTap(im, p + dt * j, dn, k * j), v = linearTap(im, p - dt * j, dn, -k * j);
        RGB delta = u + v - c * 2;
        float a = sat(1.8f - (fabsf((u - v).y()) + .35f * fabsf(delta.y())) / (sqrtf(power) + 4));
        sum += delta * a;
        w += 2 * a;
    }
    RGB answer = c + sum * ((pct * .01f) / w);
    out[p] = make_uchar4(bytec(answer.r), bytec(answer.g), bytec(answer.b), 255);
}

#undef FN
} // namespace

cudaError_t snapshot(const ushort4 *rgba, const float *reverseZ, ushort4 *dst, cudaStream_t stream) {
    copydata<<<3600, 256, 0, stream>>>(rgba, reverseZ, dst);
    return cudaPeekAtLastError();
}

cudaError_t interpolate(Endpoint left, Endpoint right, const __half *target, float phase,
                        Archive history, uchar4 *rgba, cudaStream_t stream) {
    if (history.size < 0 || history.size > 6 || !(phase >= 0 && phase <= 1))
        return cudaErrorInvalidValue;
    generate<<<dim3(60, 135), dim3(32, 8), 0, stream>>>(left, right, target, phase, history, rgba);
    return cudaPeekAtLastError();
}

cudaError_t antialias(const uchar4 *rgba, const unsigned *ids, uchar4 *scratch, uchar4 *output,
                      cudaStream_t stream) {
    dim3 grid(60, 135), block(32, 8);
    lines<<<grid, block, 0, stream>>>(rgba, ids, scratch);
    auto status = cudaPeekAtLastError();
    if (status != cudaSuccess)
        return status;
    smooth<2, 55><<<grid, block, 0, stream>>>(scratch, output);
    return cudaPeekAtLastError();
}
} // namespace fg
