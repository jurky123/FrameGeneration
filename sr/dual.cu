#include <cuda_fp8.h>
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
struct Pred {
    const H *p;
    Tx motion, prior;
    Sf state, m0, m1, hi;
    float jx, jy, kx, ky;
    int reset;
};
extern "C" __global__ void dualDecode(Pred v) {
    int x = blockIdx.x * 16 + threadIdx.x, y = blockIdx.y * 16 + threadIdx.y;
    H p[24];
#pragma unroll
    for (int j = 0; j < 3; j++) {
        uint2 u = ((const uint2 *)v.p)[1280 * y + x + j * 1280 * 736];
#pragma unroll
        for (int i = 0; i < 4; i++) {
            __half2 t = __nv_cvt_fp8x2_to_halfraw2(
                (unsigned short)((i < 2 ? u.x : u.y) >> ((i % 2) * 16)), __NV_E4M3);
            p[j * 8 + 2 * i] = t.x;
            p[j * 8 + 2 * i + 1] = t.y;
        }
    }
    float a = 8 * sig(fminf(20, fmaxf(-20, float(p[14])))),
          b = 8 * sig(fminf(20, fmaxf(-20, float(p[15]))));
    put(v.hi, x, y, a * a, b * b, a * b * tanh32(float(p[16]) * __uint_as_float(0x3da10a23)));
    put(v.m0, x, y, sig(p[0]), sig(p[1]), sig(p[10]));
    float r = p[11], g = p[12], k = p[13], m = fmaxf(r, fmaxf(g, k));
    r = __expf(r - m);
    g = __expf(g - m);
    k = __expf(k - m);
    float z = rcp((r + g) + k);
    put(v.m1, x, y, r * z, g * z, k * z);
    float2 mv = tex2D<float2>(v.motion, x, y);
    float X = fmaf(x + .5f - v.jx, 2.25f, mv.x), Y = fmaf(y + .5f - v.jy, 2.25f, mv.y);
    float4 prior = {};
    if (!v.reset && X >= 0 && Y >= 0 && X <= 2880 && Y <= 1620) {
        float u = fmaf(X, rcp(2880), __fdividef(v.kx, 1280)),
              w = fmaf(Y, rcp(1620), __fdividef(v.ky, 720));
        prior = tex2D<float4>(v.prior, (u * 1280) * (1.f / 1280), (w * 720) * (1.f / 720));
    }
    float t[4] = {prior.x, prior.y, prior.z, prior.w};
#pragma unroll
    for (int j = 0; j < 4; j++) {
        H f = h(.5f + .5f * tanh16(float(p[6 + j]) * .5f));
        H y0 = h(t[j]), c = tanh16(p[2 + j]);
        t[j] = __hfma(__hsub(H(1), f), y0, __hmul(f, c));
    }
    put(v.state, x, y, t[0], t[1], t[2], t[3]);
}
struct Encode {
    Tx rgb, depth, mv, ev, old, vel, low, hidden;
    Sf now, far, mid, copy;
    const unsigned short *phase;
    H *out;
    float jx, jy, kx, ky;
    int reset;
};
__device__ inline float lg(float t) {
    return __log2f(fmaxf(1.e-4f, fmaf(100, t, 1))) * __uint_as_float(0x3e9a209b) * .36f;
}
__device__ inline float restore(float x, float e) {
    float a = __fdividef(fminf(3, fmaxf(.0001f, x * 2.45f)), .36f);
    float b;
    asm("ex2.approx.ftz.f32 %0,%1;" : "=f"(b) : "f"(a * __log2f(10.f)));
    return __fdividef(__fdividef(b - 1, 100), e);
}
__device__ inline void put2(Sf dst, int x, int y, float2 v) {
    surf2Dwrite(__half_as_ushort(H(v.x)) | ((unsigned)__half_as_ushort(H(v.y)) << 16), dst, 4 * x, y);
}
extern "C" __global__ void dualInputs(Encode a) {
    int x = blockIdx.x * 16 + threadIdx.x, y = blockIdx.y * 16 + threadIdx.y;
    int r = min(y, 1438 - y);
    float e = tex2D<float>(a.ev, 0, 0), f = tex2D<float>(a.old, 0, 0);
    if (!e)
        e = 1;
    if (!f)
        f = 1;
    float4 rgb = tex2D<float4>(a.rgb, x, r);
    float mx = tex2D<float>(a.depth, x, r), mn = mx;
    int2 near = make_int2(x, r), far = near;
#pragma unroll
    for (int j = -1; j <= 1; j++)
        for (int i = -1; i <= 1; i++) {
            int2 p = make_int2(min(1279, max(x + i, 0)), min(719, max(r + j, 0)));
            float z = tex2D<float>(a.depth, p.x, p.y);
            if (z > mx) {
                mx = z;
                near = p;
            }
            if (z < mn) {
                mn = z;
                far = p;
            }
        }
    float2 m[3] = {tex2D<float2>(a.mv, near.x, near.y), tex2D<float2>(a.mv, x, r),
                   tex2D<float2>(a.mv, far.x, far.y)};
#pragma unroll
    for (int i = 0; i < 3; i++) {
        m[i].x = __fadd_rn(m[i].x, 0.f) * 2.25f;
        m[i].y = __fadd_rn(m[i].y, 0.f) * 2.25f;
    }
    if (y < 720) {
        put2(a.now, x, y, m[0]);
        put2(a.copy, x, y, m[0]);
        put2(a.far, x, y, m[2]);
        put2(a.mid, x, y, m[1]);
    }
    float tx = x + .5f - a.jx, ty = r + .5f - a.jy;

    float px = fmaf(tx, 2.25f, m[0].x), py = fmaf(ty, 2.25f, m[0].y);
    float h[32] = {lg(e * rgb.x), lg(e * rgb.y), lg(e * rgb.z)};
#pragma unroll
    for (int i = 0; i < 4; i++) {
        float u = fmaf(i == 3 ? x + .5f : tx, 2.25f, m[i == 3 ? 1 : i].x);
        float v = fmaf(i == 3 ? r + .5f : ty, 2.25f, m[i == 3 ? 1 : i].y);
        float4 w = rgb;
        if (!a.reset && u >= 0 && v >= 0 && u <= 2880 && v <= 1620) {
            w = tex2D<float4>(a.low, u * (1.f / 2880), v * (1.f / 1620));
            w.x = restore(w.x, f);
            w.y = restore(w.y, f);
            w.z = restore(w.z, f);
        }
        h[3 + 3 * i] = lg(e * w.x);
        h[4 + 3 * i] = lg(e * w.y);
        h[5 + 3 * i] = lg(e * w.z);
    }
    if (!a.reset) {
        float vx = m[0].x * (1.f / 2.25f), vy = m[0].y * (1.f / 2.25f);
        float2 prev = tex2D<float2>(a.vel, __saturatef((tx + a.kx + vx) * (1.f / 1280)),
                                    __saturatef((ty + a.ky + vy) * (1.f / 720)));
        float t = __fdividef(__uint_as_float(0x4110b897) * 540, 720);
        float dx = t * fmaf(-prev.x, 1.f / 2.25f, vx), dy = t * fmaf(-prev.y, 1.f / 2.25f, vy);
        float q;
        asm("sqrt.approx.ftz.f32 %0,%1;" : "=f"(q) : "f"(fmaf(dx, dx, dy * dy)));
        h[15] = __uint_as_float(0x3e64ef22) * __logf(1 + q);
        if (px >= 0 && py >= 0 && px <= 2880 && py <= 1620) {
            float u = fmaf(px, rcp(2880), __fdividef(a.kx, 1280)),
                  v = fmaf(py, rcp(1620), __fdividef(a.ky, 720));
            float4 s = tex2D<float4>(a.hidden, (u * 1280) * (1.f / 1280), (v * 720) * (1.f / 720));
            h[16] = s.x;
            h[17] = s.y;
            h[18] = s.z;
            h[19] = s.w;
        }
    }
    unsigned short jitter = a.phase[(y % 16) * 16 + x % 16] >> 9;
    H tmp[20];
#pragma unroll
    for (int j = 0; j < 20; j++) {
        H v = H(h[j]), p = __ushort_as_half(__half_as_ushort(v) & 0xfc00);
        H d = __ushort_as_half(__half_as_ushort(p) | jitter);
        tmp[j] = __ushort_as_half(__half_as_ushort(__hsub(__hadd(v, d), p)) & 0xff80);
    }

    const int idx = 1280 * y + x;
#pragma unroll
    for (int j = 0; j < 5; j++) {
        unsigned a1 = __nv_cvt_halfraw2_to_fp8x2(__halves2half2(tmp[j * 4], tmp[j * 4 + 1]),
                                                 __NV_SATFINITE, __NV_E4M3);
        unsigned a2 = __nv_cvt_halfraw2_to_fp8x2(__halves2half2(tmp[j * 4 + 2], tmp[j * 4 + 3]),
                                                 __NV_SATFINITE, __NV_E4M3);
        ((unsigned *)a.out)[j * 1280 * 736 + idx] = a1 | (a2 << 16);
    }
}
