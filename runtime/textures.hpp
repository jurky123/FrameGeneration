// Array-backed temporal textures for the optional trained endpoint.
struct Texture {
    CUarray array;
    CUtexObject tex;
    CUsurfObject surf;
};
API newTexture(Texture *t, int w, int h, int channels, int kind, int linear) try {
    CUarray_format formats[] = {CU_AD_FORMAT_HALF, CU_AD_FORMAT_FLOAT, CU_AD_FORMAT_UNORM_INT8X4,
                                CU_AD_FORMAT_SNORM_INT8X4, CU_AD_FORMAT_UNORM_INT16X4};
    CUDA_ARRAY3D_DESCRIPTOR d{};
    d.Width = w;
    d.Height = h;
    d.Format = formats[kind];
    d.NumChannels = channels;
    d.Flags = CUDA_ARRAY3D_SURFACE_LDST;
    CU(cuArray3DCreate(&t->array, &d));
    CUDA_RESOURCE_DESC r{};
    r.resType = CU_RESOURCE_TYPE_ARRAY;
    r.res.array.hArray = t->array;
    CUDA_TEXTURE_DESC desc{};
    desc.addressMode[0] = desc.addressMode[1] = CU_TR_ADDRESS_MODE_CLAMP;
    if (linear) {
        desc.filterMode = CU_TR_FILTER_MODE_LINEAR;
        desc.flags = CU_TRSF_NORMALIZED_COORDINATES;
    }
    CU(cuTexObjectCreate(&t->tex, &r, &desc, nullptr));
    CU(cuSurfObjectCreate(&t->surf, &r));
    return 0;
} catch (int i) {
    return i;
}
API copyTexture(Texture *t, CUdeviceptr ptr, int row, int height, CUstream stream) try {
    CUDA_MEMCPY2D m{};
    m.srcMemoryType = CU_MEMORYTYPE_DEVICE;
    m.srcDevice = ptr;
    m.srcPitch = row;
    m.dstMemoryType = CU_MEMORYTYPE_ARRAY;
    m.dstArray = t->array;
    m.WidthInBytes = row;
    m.Height = height;
    CU(cuMemcpy2DAsync(&m, stream));
    return 0;
} catch (int i) {
    return i;
}
API freeTexture(Texture *t) try {
    CU(cuSurfObjectDestroy(t->surf));
    CU(cuTexObjectDestroy(t->tex));
    CU(cuArrayDestroy(t->array));
    return 0;
} catch (int i) {
    return i;
}
