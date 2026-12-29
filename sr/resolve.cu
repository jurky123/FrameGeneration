#include <cuda_fp16.h>
using H = __half;
using Tx = cudaTextureObject_t;
using Sf = cudaSurfaceObject_t;
__device__ inline float h(float x) { return float(H(x)); }
__device__ inline float rcp(float x) {
    float y;
    asm("rcp.approx.ftz.f32 %0,%1;" : "=f"(y) : "f"(x));
    return y;
}
__device__ inline float tanh16(float a) {
    unsigned short q = __half_as_ushort(H(a)), r;
    asm("tanh.approx.f16 %0,%1;" : "=h"(r) : "h"(q));
    return float(__ushort_as_half(r));
}
__device__ inline float tanh32(float x) {
    float u = fabsf(x);
    if (u >= .6f)
        return copysignf(u >= __uint_as_float(0x41102CB4) ? 1 : fmaf(-2, rcp(__expf(u * 2) + 1), 1),
                         x);
    float q = x * x;
    float p = fmaf(__uint_as_float(0x3C80F082), q, __uint_as_float(0xBD563CAE));
    p = fmaf(p, q, __uint_as_float(0x3E085941));
    p = fmaf(p, q, __uint_as_float(0xBEAAA9ED));
    return fmaf(fmaf(p, q, 0.f), x, x);
}
__device__ inline void put(Sf dst, int x, int y, float r, float g, float b, float a = 0) {
    asm volatile("sust.p.2d.v4.b32.zero [%0,{%1,%2}],{%3,%4,%5,%6};" ::"l"(dst), "r"(x), "r"(y),
                 "f"(r), "f"(g), "f"(b), "f"(a)
                 : "memory");
}
__device__ inline float sig(float x) { return h(rcp(__expf(-x) + 1)); }

__device__ inline float lg(float t) {
    return __log2f(fmaxf(1.e-4f, fmaf(100, t, 1))) * __uint_as_float(0x3e9a209b) * .36f;
}
__device__ inline float restore(float x, float e) {
    float a = __fdividef(fminf(3, fmaxf(.0001f, x * 2.45f)), .36f);
    float b;
    asm("ex2.approx.ftz.f32 %0,%1;" : "=f"(b) : "f"(a * __log2f(10.f)));
    return __fdividef(__fdividef(b - 1, 100), e);
}
__device__ inline H filter5(H *u, bool flip) {
    const unsigned taps[5] = {0xbd295c21, 0x3db2c4cb, 0x3f1ec65f, 0x3ebe87a5, 0xbd1cd094};
    H minv = u[0], maxv = u[0], t = 0;
#pragma unroll
    for (int l = 0; l < 5; l++) {
        minv = __hmin(minv, u[l]);
        maxv = __hmax(maxv, u[l]);
        t = __hfma(H(__uint_as_float(taps[flip ? 4 - l : l])), u[l], t);
    }
    return __hmin(__hmax(minv, t), maxv);
}
__device__ inline float basevalue(float x, float e) {
    float u = __fdividef(fminf(3, fmaxf(.0001f, x)), .36f), v;
    asm("ex2.approx.ftz.f32 %0,%1;" : "=f"(v) : "f"(u * __log2f(10.f)));
    return v - 1;
}
__device__ inline float linear(float x, float e) {
    return __fdividef(__fdividef(basevalue(x, e), 100), e);
}
// M 3:2 reconstruction. A lane calculates a vertical pair; adjacent lanes share the recurrent proxy.
struct Blend {
    Tx rgb, ev, old, m0, m1, hi, prior, near, far, mid;
    Sf hist;
    ushort4 *tmp;
    Sf low;
    float jx, jy;
    int reset;
    Sf proxy;
};
__device__ inline float2 fetchmv(Tx t, int x, int y) {
    float4 v;
    asm("tex.base.2d.v4.f32.s32 {%0,%1,%2,%3},[%4,{%5,%6}];"
        : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
        : "l"(t), "r"(x), "r"(y));
    return make_float2(v.x, v.y);
}
struct Ax {
    float a, m, e, b, t, w;
};
__device__ inline Ax axis(float pos, float inv) {
    float org = floorf(pos - .5f) + .5f;
    float x = __saturatef(pos - org), t = x * x, u = x * t;
    float a = fmaf(x + u, -.5f, t), b = 1 + fmaf(u, 1.5f, -t * 2.5f), e = .5f * (u - t);
    float c = ((1 - a) - b) - e;
    return {(org - 1) * inv, (org + __fdividef(c, b + c)) * inv, (org + 2) * inv, a, b + c, e};
}
__device__ inline float3 prev_rgb(const Blend &a, float x, float y, int ix, int iy, float f) {
    if (a.reset || x < 0 || y < 0 || x > 2880 || y > 1620) {
        auto t = tex2D<float4>(a.rgb, min(1279, max(0, ix)), min(719, max(0, iy)));
        return make_float3(lg(f * t.x), lg(f * t.y), lg(f * t.z));
    }
    Ax s = axis(x, rcp(2880)), t = axis(y, rcp(1620));
    float3 v = {};
    float w = 0;
#define TAP(X, Y, F)                                                                                  \
    {                                                                                                 \
        float4 p = tex2D<float4>(a.prior, X, Y);                                                      \
        float q = F;                                                                                  \
        w += q;                                                                                       \
        v.x = fmaf(p.x, q, v.x);                                                                      \
        v.y = fmaf(p.y, q, v.y);                                                                      \
        v.z = fmaf(p.z, q, v.z);                                                                      \
    }
    TAP(s.a, t.m, s.b * t.t)
    TAP(s.m, t.a, t.b * s.t)
    TAP(s.m, t.m, s.t * t.t)
    TAP(s.m, t.e, t.w * s.t)
    TAP(s.e, t.m, s.w * t.t)
#undef TAP
    return make_float3(v.x * rcp(w), v.y * rcp(w), v.z * rcp(w));
}
__device__ inline float log_color(float y) { return isfinite(y) ? lg(fminf(32752, y)) : 0; }
__device__ inline void accumulate(const Blend &a, float tx, float ty, int ix, int iy, float e,
                                  float *v) {
    H sum[9] = {};
    float den = 0;
    H u = H((ix + .5f) - tx);
    int branch = int(floorf(ty - .5f)) - iy;
    H t = __hsub(H((iy + branch + .5f) - ty), H(branch));
#pragma unroll
    for (int i = -1; i <= 1; i++) {
        H dx = __hadd(u, H(i));
#pragma unroll
        for (int j = -1; j <= 1; j++) {
            int px = min(max(ix + i, 0), 1279), py = min(max(iy + j, 0), 719);
            auto color = tex2D<float4>(a.rgb, px, py);
            auto m = tex2D<float4>(a.m1, px, py), n = tex2D<float4>(a.m0, px, py),
                 p = tex2D<float4>(a.hi, px, py);
            H dy = __hadd(t, H(j));
            H A = H(p.x * __uint_as_float(0xbf38a8c1)), B = H(p.y * __uint_as_float(0xbf38a8c1)),
              C = H(p.z * __uint_as_float(0xbfb8a8c1));
            H z = __hfma(__hmul(dx, dy), C, __hfma(__hmul(dy, dy), B, __hmul(__hmul(dx, dx), A)));
            float scale;
            asm("ex2.approx.ftz.f32 %0,%1;" : "=f"(scale) : "f"(float(z)));
            H weight = H(scale);
            float src[9] = {log_color(e * color.x),
                            log_color(e * color.y),
                            log_color(e * color.z),
                            m.x,
                            m.y,
                            m.z,
                            n.x,
                            n.y,
                            n.z};
#pragma unroll
            for (int k = 0; k < 9; k++)
                sum[k] = __hfma(weight, H(src[k]), sum[k]);
            den += scale;
        }
    }
    for (int k = 0; k < 9; k++)
        v[k] = rcp(den) * float(sum[k]);
    v[9] = den;
}
__device__ inline void sparse(const Blend &a, float tx, float ty, int ix, int iy, float e, float *v) {
    H sum[9] = {};
    float den = 0;
    H u = H((ix + .5f) - tx);
    int branch = int(floorf(ty - .5f)) - iy;
    H t = __hsub(H((iy + branch + .5f) - ty), H(branch));
#pragma unroll
    for (int i = 0; i <= 1; i++) {
        H dx = __hadd(u, H(i));
#pragma unroll
        for (int j = 0; j <= 1; j++) {
            int px = min(max(ix + i, 0), 1279), py = min(max(iy + j, 0), 719);
            auto color = tex2D<float4>(a.rgb, px, py);
            auto m = tex2D<float4>(a.m1, px, py), n = tex2D<float4>(a.m0, px, py),
                 p = tex2D<float4>(a.hi, px, py);
            H dy = __hadd(t, H(j));
            H A = H(p.x * __uint_as_float(0xbf38a8c1)), B = H(p.y * __uint_as_float(0xbf38a8c1)),
              C = H(p.z * __uint_as_float(0xbfb8a8c1));
            H z = __hfma(__hmul(dx, dy), C, __hfma(__hmul(dy, dy), B, __hmul(__hmul(dx, dx), A)));
            float scale;
            asm("ex2.approx.ftz.f32 %0,%1;" : "=f"(scale) : "f"(float(z)));
            H weight = H(scale);
            float src[9] = {log_color(e * color.x),
                            log_color(e * color.y),
                            log_color(e * color.z),
                            m.x,
                            m.y,
                            m.z,
                            n.x,
                            n.y,
                            n.z};
#pragma unroll
            for (int k = 0; k < 9; k++)
                sum[k] = __hfma(weight, H(src[k]), sum[k]);
            den += scale;
        }
    }
    for (int k = 0; k < 9; k++)
        v[k] = rcp(den) * float(sum[k]);
    v[9] = den;
}
__device__ inline unsigned channel(float x, float top) {
    return unsigned(fminf(top, fmaxf(0, fmaf(lg(x) * __uint_as_float(0x3ed0fac6), top, .5f))));
}
__device__ unsigned short quant10(float f) {
    unsigned n = __float2uint_rn(floorf(__saturatef(f) * 16384.f) * (1023.f / 16384.f));
    return (n << 6) | (n >> 4);
}
extern "C" __global__ void bridgeMap(Blend a) {
    int x = blockIdx.x * 16 + threadIdx.x, y = 2 * (blockIdx.y * 16 + threadIdx.y);
    if (y >= 1620)
        return;
    float e = tex2D<float>(a.ev, 0, 0), f = tex2D<float>(a.old, 0, 0);
    if (!e)
        e = 1;
    if (!f)
        f = 1;
    float sx = __uint_as_float(0x3ee38e39), tx = fmaf(x + .5f, sx, a.jx),
          ty0 = fmaf(y + .5f, sx, a.jy);
    int ix = int(floorf(tx - .5f)), iy = int(floorf(ty0 - .5f));

    // Vote across the same 16x4 tile using the existing endpoint motion range.
    bool wide = false;
    for (int r_ = 0; r_ < 2; r_++) {
        int bx_ = int(floorf(tx)), by_ = int(floorf(fmaf(y + r_ + .5f, sx, a.jy)));
        auto a_ = fetchmv(a.near, bx_, by_), b_ = fetchmv(a.far, bx_, by_);
        float d_ = a_.x - b_.x, e_ = a_.y - b_.y;
        wide = wide || d_ * d_ + e_ * e_ > .0225f;
    }
    bool edge = __any_sync(0xffffffff, wide);
    float total[3] = {};
#pragma unroll 1
    for (int r = 0; r < 2; r++) {
        float ty = fmaf(y + r + .5f, sx, a.jy);
        float v[10];
        if (edge)
            accumulate(a, tx, ty, ix, iy, e, v);
        else
            sparse(a, tx, ty, ix, iy, e, v);
        int bx = int(floorf(tx)), by = int(floorf(ty));
        auto m = fetchmv(a.near, bx, by),
             n = tex2D<float2>(a.mid, tx * (1.f / 1280), ty * (1.f / 720)), p = fetchmv(a.far, bx, by);

        float vals[3];
        if ((m.x - p.x) * (m.x - p.x) + (m.y - p.y) * (m.y - p.y) > .0225f) {
            float u = v[3], w = v[4];
            if (u < w) {
                float2 h = m;
                m = n;
                n = h;
                float z = u;
                u = w;
                w = z;
            }
            if (w < v[5]) {
                w = v[5];
                n = p;
            }
            if (u < w) {
                float2 h = m;
                m = n;
                n = h;
                float z = u;
                u = w;
                w = z;
            }
            u = __saturatef(fmaf(1.1f, u, -.05f));
            w = __saturatef(fmaf(1.1f, w, -.05f));
            float inv = rcp(fmaxf(0, u + w));
            w *= inv;
            u *= inv;
            if (w < 1.f / 255) {
                w = 0;
                u = 1;
            }
            auto l = prev_rgb(a, x + .5f + m.x, y + r + .5f + m.y, bx, by, f);
            float3 b = {};
            if (w > 0)
                b = prev_rgb(a, x + .5f + n.x, y + r + .5f + n.y, bx, by, f);
            float local[3] = {fmaf(u, l.x, w * b.x), fmaf(u, l.y, w * b.y), fmaf(u, l.z, w * b.z)};

            for (int u_ = 0; u_ < 3; u_++)
                vals[u_] = local[u_];
        } else {

            auto mv = tex2D<float2>(a.mid, tx * (1.f / 1280), ty * (1.f / 720));
            auto l = prev_rgb(a, x + .5f + mv.x, y + r + .5f + mv.y, bx, by, f);
            float local[3] = {l.x, l.y, l.z};

            for (int u_ = 0; u_ < 3; u_++)
                vals[u_] = local[u_];
        }
        float coeff = __saturatef((__uint_as_float(0x40303156) * v[9]) * v[6]);
        float t0 = fmaf(coeff, 1 - v[7], v[7]), t1 = fmaf(coeff, 1 - v[8], v[8]);
        float old[3], now[3], z[3], out[3];
#pragma unroll
        for (int k = 0; k < 3; k++) {
            old[k] = e * linear(vals[k], f);
            now[k] = linear(v[k], 1);
            z[k] = fmaf(fmaf(.01f, basevalue(v[k], 1), -old[k]), t0, old[k]);
            out[k] = fmaf(fmaf(.01f, basevalue(v[k], 1), -old[k]), t1, old[k]);
        }
        bool bad = !isfinite(z[0] + z[1] + z[2]), bad2 = !isfinite(out[0] + out[1] + out[2]);
        for (int k = 0; k < 3; k++) {
            if (bad)
                z[k] = now[k];
            if (bad2)
                out[k] = now[k];
            total[k] += z[k];
        }

        put(a.hist, x, y + r, lg(z[0]), lg(z[1]), lg(z[2]));
        a.tmp[(y + r) * 2880 + x] = make_ushort4(
            __half_as_ushort(__float2half_rn(channel(out[0], 2047) * __uint_as_float(0x3a9ce069))),
            __half_as_ushort(__float2half_rn(channel(out[1], 2047) * __uint_as_float(0x3a9ce069))),
            __half_as_ushort(__float2half_rn(channel(out[2], 1023) * __uint_as_float(0x3b1cf40a))), 0);
    }
    for (int k = 0; k < 3; k++) {
        float t = (total[k] + __shfl_xor_sync(__activemask(), total[k], 1)) * .25f;
        total[k] = lg(t) * __uint_as_float(0x3ed0fac6);
    }
    if (!(x & 1)) {
        put(a.low, x / 2, y / 2, total[0], total[1], total[2]);
        surf2Dwrite(make_ushort4(quant10(total[0]), quant10(total[1]), quant10(total[2]), 0), a.proxy,
                    x * 4, y / 2);
    }
}

namespace tilepass {
struct Output {
    const ushort4 *tmp;
    Tx ev, rgb;
    float4 *out;
    float jx, jy;
};

// Horizontal filter for 16 output columns, shared across 16 vertically overlapping filter footprints.
__device__ inline __half2 filt(__half2 *a, int flip) {
    const unsigned taps[5] = {0xbd295c21, 0x3db2c4cb, 0x3f1ec65f, 0x3ebe87a5, 0xbd1cd094};
    __half2 mn = a[0], mx = a[0], v = __float2half2_rn(0);
#pragma unroll
    for (int i = 0; i < 5; i++) {
        mn = __hmin2(mn, a[i]);
        mx = __hmax2(mx, a[i]);
        v = __hfma2(__float2half2_rn(__uint_as_float(taps[flip ? 4 - i : i])), a[i], v);
    }
    return __hmin2(mx, __hmax2(mn, v));
}
extern "C" __global__ void tiled(Output a) {
    __shared__ __half2 rg[28][16];
    __shared__ H bl[28][16];
    int i = threadIdx.x, j = threadIdx.y, x = blockIdx.x * 16 + i, y = blockIdx.y * 16 + j;
    int X = x * 3 / 2 + (x & 1), Y = j * 3 / 2 + (j & 1);
#pragma unroll
    for (int k = j; k < 28; k += 16) {
        int row = min(1619, max(0, int(blockIdx.y) * 24 + k - 2));
        __half2 c[5];
        H b[5];
#pragma unroll
        for (int n = 0; n < 5; n++) {
            ushort4 z = a.tmp[row * 2880 + min(2879, max(0, X + n - 2))];
            c[n] = __halves2half2(__ushort_as_half(z.x), __ushort_as_half(z.y));
            b[n] = __ushort_as_half(z.z);
        }
        rg[k][i] = filt(c, x & 1);
        bl[k][i] = filter5(b, x & 1);
    }
    __syncthreads();
    if (y >= 1080)
        return;
    __half2 c[5];
    H b[5];
#pragma unroll
    for (int k = 0; k < 5; k++) {
        c[k] = rg[Y + k][i];
        b[k] = bl[Y + k][i];
    }
    __half2 d = filt(c, y & 1);
    H z = filter5(b, y & 1);
    float e = tex2D<float>(a.ev, 0, 0);
    if (!e)
        e = 1;
    a.out[y * 1920 + x] = make_float4(linear(d.x, e), linear(d.y, e), linear(z, e), 1.f);
}
} // namespace tilepass

// Exposure uses the arithmetic mean of saturating linear luminance.
struct MeterM {
    Tx rgb;
    const float *in;
    float *out;
    Sf ev;
    int n;
};
extern "C" __global__ void meterM(MeterM m) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (m.rgb) {
        if (i >= 518400)
            return;
        int x = int((i % 960) * rcp(959.f) * 1279.f + .5f),
            y = int((i / 960) * rcp(539.f) * 719.f + .5f);
        auto p = tex2D<float4>(m.rgb, x, y);
        m.out[i] = fminf(10000, fmaxf(0, ((p.x + 2 * p.y) + p.z) * .25f)) * __uint_as_float(906064942);
        return;
    }
    float sum = 0;
    for (; i < m.n; i += gridDim.x * 256)
        sum += m.in[i];
    for (int t = 16; t; t >>= 1)
        sum += __shfl_down_sync(0xffffffff, sum, t);
    __shared__ float warp[8];
    if (threadIdx.x % 32 == 0)
        warp[threadIdx.x / 32] = sum;
    __syncthreads();
    if (threadIdx.x < 8) {
        float z = warp[threadIdx.x];
        for (int t = 4; t; t >>= 1)
            z += __shfl_down_sync(255, z, t);
        if (!threadIdx.x) {
            if (m.ev) {
                float v = float(0.23547087609767914 / fmax(.005, double(z)));
                asm volatile("sust.p.2d.b32.zero [%0,{%1,%1}],{%2};" ::"l"(m.ev), "r"(0), "f"(v)
                             : "memory");
            } else
                m.out[blockIdx.x] = z;
        }
    }
}
