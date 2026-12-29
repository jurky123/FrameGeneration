// Four-sample reversed-Z and R8_UINT attachments to the shared visibility buffer.
cbuffer Layout : register(b0) {
    float2 reserved;
    uint offsetZ, offsetID; // byte offsets
};
Texture2DMS<float,4> depth4 : register(t0);
Texture2DMS<uint,4> id4 : register(t1);
RWByteAddressBuffer dst : register(u0);

[numthreads(16,8,1)]
void pack(uint3 p : SV_DispatchThreadID) {
    uint4 z, id;
    [unroll] for (int s = 0; s < 4; ++s) {
        z[s] = f32tof16(min(65504., 10. / max(depth4.Load(p.xy, s), 1e-12)));
        id[s] = id4.Load(p.xy, s);
    }
    uint pixel = p.x + 1920 * p.y;
    dst.Store2(offsetZ + 8 * pixel, uint2(z.x | (z.y << 16), z.z | (z.w << 16)));
    dst.Store(offsetID + 4 * pixel, id.x | (id.y << 8) | (id.z << 16) | (id.w << 24));
}
