#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

// 1920x1080 output, 1280x720 shaded keys. Linear positive depths, same units
// throughout. Coordinates in this GPU interface are integer at pixel centers.
namespace fg {
struct Projection {
    // Each row evaluates (a*x + b*y + c)*z + d. Divide rows 0 and 1 by
    // row 2 to obtain source pixel coordinates. Row 2 is the source depth.
    float m[12];
    float jx, jy; // source jitter, input pixels, used only by the archive
    __device__ float row(int i, float x, float y, float z) const {
        return ((m[i] * x + m[i + 1] * y) + m[i + 2]) * z + m[i + 3];
    }
    __device__ bool project(float x, float y, float z, float &u, float &v, float &q) const {
        float a = z >= 65504 ? 1.e8f : z;
        q = row(8, x, y, a);
        if (q <= 0)
            return false;
        u = row(0, x, y, a) / q;
        v = row(4, x, y, a) / q;
        if (z >= 65504)
            q = 65504;
        return q > 1 && u >= -.5f && u < 1919.5f && v >= -.5f && v < 1079.5f;
    }
};

struct Endpoint {
    // Linear HDR RGBA, 1920x1080, unnormalized coordinates with bilinear
    // filtering and clamp addressing. The caller owns the SR implementation.
    cudaTextureObject_t color;
    const __half *depth; // four interleaved samples per output pixel
    Projection fromTarget;
    // When supplied, color is the 2880x1620 pre-resolve log-HDR map.
    cudaTextureObject_t exposure = 0;
};

struct Archive {
    const ushort4 *color[6]; // RGB and positive linear depth in FP16, newest first
    Projection mat[6];
    int size;
};

cudaError_t snapshot(const ushort4 *rgba16, const float *reverseZ, ushort4 *dst, cudaStream_t stream);
cudaError_t interpolate(Endpoint left, Endpoint right, const __half *targetDepth, float phase,
                        Archive history, uchar4 *rgba, cudaStream_t stream);
// IDs: one uint32 per pixel, four local 8-bit labels. All images must be distinct.
cudaError_t antialias(const uchar4 *rgba, const unsigned *ids, uchar4 *scratch, uchar4 *output,
                      cudaStream_t stream);
} // namespace fg
