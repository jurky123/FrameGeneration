#include <cuda_fp16.h>
#include <cuda_fp8.h>
using H = __half;
using V = __half2;
using U = unsigned;
using S = unsigned short;
#define D __device__ __forceinline__
#define LOOP _Pragma("unroll")
D U bits(V v) { return *reinterpret_cast<U *>(&v); }
D V vec(U v) { return *reinterpret_cast<V *>(&v); }
D V rep(float v) { return __float2half2_rn(v); }
D S pack(V x) { return __nv_cvt_halfraw2_to_fp8x2(x, __NV_SATFINITE, __NV_E4M3); }
D V unpack(S x) { return __nv_cvt_fp8x2_to_halfraw2(x, __NV_E4M3); }
D U cat(V x, V y) { return U(pack(x)) | (U(pack(y)) << 16); }
D int lane() { return threadIdx.x & 31; }
struct Tile {
    V a, b;
};
struct A {
    U a, b, c, d;
};
D A group(Tile x, Tile y, Tile z, Tile w) {
    return {cat(x.a, z.a), cat(x.b, z.b), cat(y.a, w.a), cat(y.b, w.b)};
}
D Tile mul(A a, uint2 b, Tile t) {
    U u = bits(t.a), v = bits(t.b);
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};"
        : "+r"(u), "+r"(v)
        : "r"(a.a), "r"(a.b), "r"(a.c), "r"(a.d), "r"(b.x), "r"(b.y));
    return {vec(u), vec(v)};
}
D U transpose(V x) {
    U t;
    asm("movmatrix.sync.aligned.m8n8.trans.b16 %0,%1;" : "=r"(t) : "r"(bits(x)));
    return t;
}
D Tile av(Tile x, Tile y, Tile z) {
    U u = 0, v = 0;
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};"
        : "+r"(u), "+r"(v)
        : "r"(bits(x.a)), "r"(bits(x.b)), "r"(bits(y.a)), "r"(bits(y.b)), "r"(transpose(z.a)),
          "r"(transpose(z.b)));
    return {vec(u), vec(v)};
}
D H sum16(V a, V b) {
    V v = __hadd2_rn(a, b);
    v = __hadd2_rn(v, vec(__shfl_xor_sync(~0u, bits(v), 1)));
    v = __hadd2_rn(v, vec(__shfl_xor_sync(~0u, bits(v), 2)));
    return __hadd(v.x, v.y);
}
template <int N> D V square(V (&x)[N], int j) {
    V v[N / 2];
    LOOP for (int i = 0; i < N / 2; i++) v[i] = __hmul2_rn(x[i * 2 + j], x[i * 2 + j]);
    LOOP for (int s = 1; s < N / 2; s *= 2) {
        LOOP for (int i = 0; i + s < N / 2; i += 2 * s) v[i] = __hadd2_rn(v[i], v[i + s]);
    }
    return v[0];
}
template <int N> D void norm(Tile (&x)[N], const V *w, A (&out)[N / 4]) {
    V a[N], b[N];
    LOOP for (int i = 0; i < N; i++) {
        a[i] = x[i].a;
        b[i] = x[i].b;
    }
    H l = hrsqrt(__hadd(sum16(square(a, 0), square(a, 1)), H(0.0001220703125f)));
    H r = hrsqrt(__hadd(sum16(square(b, 0), square(b, 1)), H(0.0001220703125f)));
    LOOP for (int j = 0; j < N / 4; j++) {
        Tile y[4];
        LOOP for (int i = 0; i < 4; i++) {
            V f = w[(j * 4 + i) * 4 + (lane() & 3)];
            y[i] = {__hmul2_rn(a[j * 4 + i], __hmul2_rn(__half2half2(l), f)),
                    __hmul2_rn(b[j * 4 + i], __hmul2_rn(__half2half2(r), f))};
        }
        out[j] = group(y[0], y[1], y[2], y[3]);
    }
}
D V act(V t) {
    V q = __hmax2(rep(-2), __hmin2(rep(2), t));
    return __hmul2_rn(t,
                      __hfma2(q, __hfma2(__habs2(q), rep(-.0810546875f), rep(.412109375f)), rep(.5f)));
}
D V ex(V a) {
    V q = __hmul2_rn(a, rep(.09722317010164261f / 5.65685424949f));
    q = __hmin2(rep(.55615234375f), __hmax2(rep(-.55615234375f), q));
    V z = __hfma2(q, __hfma2(q, __hneg2(q), rep(.92724609375f)), rep(1.375f));
    return vec(((bits(z) << 5) & 0xffe0ffe0u) ^ 0x80008000u);
}
D void soft(V &a, V &b) {
    a = ex(a);
    b = ex(b);
    V coeff = __half2half2(hrcp(sum16(a, b)));
    a = __hmul2_rn(a, coeff);
    b = __hmul2_rn(b, coeff);
}
template <int K> D Tile linear(A (&x)[K], const uint2 *w, int n, Tile t) {
    LOOP for (int k = 0; k < K; k++) t = mul(x[k], w[(n * K + k) * 32 + lane()], t);
    return t;
}
struct Params {
    const V *x;
    S *out;
    const V *scale;
    const uint2 *qkv;
    const uint2 *proj;
    const V *b;
    const V *pos;
    const V *scale2;
    const uint2 *up;
    const V *bu;
    const uint2 *down;
    const V *bd;
    int count, width, height, px, py;
};
template <int N, int HEADS> D void attention(Tile (&x)[N], Params p) {
    A u[N / 4];
    norm(x, p.scale, u);
    int r = lane() / 4, j = lane() % 4;
    LOOP for (int i = 0; i < N; i++) {
        V b = p.b[i * 4 + j];
        x[i] = {__hadd2_rn(x[i].a, b), __hadd2_rn(x[i].b, b)};
    }
#pragma unroll 1
    for (int h = 0; h < HEADS; h++) {
        Tile z[4];
        Tile zero = {rep(0), rep(0)};
        LOOP for (int i = 0; i < 4; i++) z[i] = linear(u, p.qkv, h * 4 + i, zero);
        A q = group(z[0], z[1], z[2], z[3]);
        const V *a = p.pos + h * 128 + r * 8 + j;
        Tile l = mul(q, {q.a, q.c}, {a[0], a[64]});
        Tile g = mul(q, {q.b, q.d}, {a[4], a[68]});
        soft(l.a, g.a);
        soft(l.b, g.b);
        LOOP for (int i = 0; i < 4; i++) z[i] = av(l, g, linear(u, p.qkv, (HEADS + h) * 4 + i, zero));
        A t = group(z[0], z[1], z[2], z[3]);
        LOOP for (int i = 0; i < N; i++) x[i] = mul(t, p.proj[(i * HEADS + h) * 32 + lane()], x[i]);
    }
}
template <int N> D void mlp(Tile (&x)[N], Params p) {
    A u[N / 4];
    norm(x, p.scale2, u);
    int j = lane() % 4;
    LOOP for (int i = 0; i < N; i++) {
        V b = p.bd[i * 4 + j];
        x[i] = {__hadd2_rn(x[i].a, b), __hadd2_rn(x[i].b, b)};
    }
#pragma unroll 1
    for (int h = 0; h < N; h++) {
        Tile z[4];
        LOOP for (int i = 0; i < 4; i++) {
            V b = p.bu[(h * 4 + i) * 4 + j];
            Tile y = linear(u, p.up, h * 4 + i, {b, b});
            z[i] = {act(y.a), act(y.b)};
        }
        A t = group(z[0], z[1], z[2], z[3]);
        LOOP for (int i = 0; i < N; i++) x[i] = mul(t, p.down[(i * N + h) * 32 + lane()], x[i]);
    }
}
D int reflect(int x, int n) {
    x = abs(x);
    return min(x, n + n - 2 - x);
}
template <int N, int HEADS> D void block(Params p) {
    int w = blockIdx.x * 4 + threadIdx.x / 32;
    if (w >= p.count)
        return;
    int row = lane() / 4, j = lane() % 4;
    int nx = (p.width + 2 * p.px) / 4;
    int x = w % nx * 4 + (row & 3) - p.px, y = w / nx * 4 + row / 4 - p.py;
    int cx = reflect(x, p.width);
    int r0 = (reflect(y, p.height) * p.width + cx) * N * 4 + j;
    int r1 = (reflect(y + 2, p.height) * p.width + cx) * N * 4 + j;
    Tile xx[N];
    if (HEADS < 0) {
        LOOP for (int i = 0; i < N; i++) xx[i] = {p.x[r0 + i * 4], p.x[r1 + i * 4]};
    } else {
        const S *a = (const S *)p.x;
        LOOP for (int i = 0; i < N; i++) xx[i] = {unpack(a[r0 + i * 4]), unpack(a[r1 + i * 4])};
    }
    attention<N, (HEADS < 0 ? -HEADS : HEADS)>(xx, p);
    mlp(xx, p);
    bool valid = unsigned(x) < unsigned(p.width);
    LOOP for (int i = 0; i < N; i++) {
        if (valid && unsigned(y) < unsigned(p.height))
            p.out[r0 + i * 4] = pack(xx[i].a);
        if (valid && unsigned(y + 2) < unsigned(p.height))
            p.out[r1 + i * 4] = pack(xx[i].b);
    }
}
extern "C" __global__ void warp64(Params p) { block<8, 2>(p); }
extern "C" __global__ void warp96(Params p) { block<12, 4>(p); }
extern "C" __global__ void warp128(Params p) { block<16, 4>(p); }
extern "C" __global__ void up64(Params p) { block<8, -2>(p); }
extern "C" __global__ void up96(Params p) { block<12, -4>(p); }

struct Lin {
    const S *x;
    const uint2 *weight;
    const V *bias;
    S *y;
    const S *skip;
    int width, height, odd;
};
D U pair8(const S *v, int j) { return U(v[j]) | (U(v[j + 8]) << 16); }
D int sourceRow(int r, int width, int delta) {
    return (r / width) * (width - delta * 2) + reflect(r % width - delta, width - delta * 2);
}
// mode 0 = image embedding, 1 = downsample, 2 = upsample with skip, 3 = output projection
D U read4(const S *src, int i, int j) {
    const U *x = (const U *)src;
    int t = i / 16;
    U lo = x[t + (j / 2) * 1280 * 736] >> ((j & 1) * 16);
    U hi = j < 2 ? x[t + 4 * 1280 * 736] >> ((j & 1) * 16) : 0;
    return (lo & 65535u) | (hi << 16);
}
template <int K, int C, int M, int T> D void project(Lin p) {
    int w = blockIdx.x * 4 + threadIdx.x / 32;
    int width = p.width, height = p.height, r = w * 16 + lane() / 4, j = lane() % 4;
    int n = blockIdx.y * T;
    if (w * 16 >= width * height)
        return;
    Tile acc[T];
    LOOP for (int i = 0; i < T; i++) {
        V b = p.bias[(n + i) * 4 + j];
        acc[i] = {b, b};
    }
    LOOP for (int k = 0; k < K / 32; k++) {
        A u;
        int a[2] = {};
        int off = 16 * k;
        LOOP for (int b = 0; b < 2; b++) {
            int t = min(r + b * 8, width * height - 1);
            if constexpr (M < 2) {
                int quadrant = k / (K / 128);
                a[b] = ((t / width * 2 + quadrant / 2) * 2 * width + 2 * (t % width) + quadrant % 2) *
                           (K / 8) +
                       off % (K / 8);
            } else if (M == 2)
                a[b] = sourceRow(t, width, p.odd) * (K / 2) + off;
            else
                a[b] = t * (K / 2) + off;
        }
        if (M == 0) {
            u = {read4(p.x, a[0], j), read4(p.x, a[1], j), read4(p.x, a[0], j + 4),
                 read4(p.x, a[1], j + 4)};
        } else {
            u = {pair8(p.x + a[0], j), pair8(p.x + a[1], j), pair8(p.x + a[0], j + 4),
                 pair8(p.x + a[1], j + 4)};
        }
        LOOP for (int i = 0; i < T; i++) acc[i] =
            mul(u, p.weight[((n + i) * (K / 32) + k) * 32 + lane()], acc[i]);
    }
    LOOP for (int i = 0; i < T; i++) {
        int f = (n + i) * 4 + j;
        LOOP for (int b = 0; b < 2; b++) {
            int t = r + b * 8;
            if (t >= width * height)
                continue;
            V y = b ? acc[i].b : acc[i].a;
            if (M < 2) {
                p.y[t * (C / 2) + f] = pack(__hmin2(rep(6.28125f), __hmax2(rep(-6.28125f), y)));
            } else {
                int q = f / (C / 2), k = f % (C / 2),
                    out = (t / width * 2 + q / 2) * 2 * width + 2 * (t % width) + q % 2;
                if constexpr (M == 3) {
                    if (k < 12)
                        p.y[((k / 4) * 1280 * 736 + out) * 4 + k % 4] = pack(y);
                    continue;
                }
                V a = unpack(pack(y));
                if (M == 2)
                    a = __hadd2_rn(a,
                                   unpack(p.skip[sourceRow(out, 2 * width, p.odd * 2) * (C / 2) + k]));
                ((V *)p.y)[out * (C / 2) + k] = a;
            }
        }
    }
}
extern "C" __global__ void embed(Lin p) { project<128, 64, 0, 8>(p); }
extern "C" __global__ void d0(Lin p) { project<256, 96, 1, 6>(p); }
extern "C" __global__ void d1(Lin p) { project<384, 128, 1, 8>(p); }
extern "C" __global__ void u8(Lin p) { project<128, 96, 2, 6>(p); }
extern "C" __global__ void u9(Lin p) { project<96, 64, 2, 8>(p); }
extern "C" __global__ void pred(Lin p) { project<64, 32, 3, 4>(p); }
