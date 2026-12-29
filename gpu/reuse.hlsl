// The shaded pass packs albedo in RGB and the surface label in the upper byte.
// The viewport starts at -jitter, so low-res indices subtract jitter.
cbuffer Args:register(b0){float2 jitter; uint offsetZ,offsetID;}
RWByteAddressBuffer dst:register(u0);
Texture2D<float> z:register(t0);
Texture2D<uint> ids:register(t1);
[numthreads(16,8,1)]
void lift(uint3 p:SV_DispatchThreadID){
 float2 q=(float2(p.xy)+.5)*(2./3.)-jitter;
 const float4 dx=float4(-1,3,-3,1)/12.;
 const float4 dy=float4(-3,-1,1,3)/12.;
 uint4 tag,dep;
 [unroll]for(int i=0;i<4;i++){
    int2 a=clamp(int2(floor(q+float2(dx[i],dy[i]))),int2(0,0),int2(1279,719));
    tag[i]=ids.Load(int3(a,0)) >> 24; // RGB in low 24 bits
    dep[i]=f32tof16(min(65504.,10./max(1e-12,z.Load(int3(a,0)))));
 }
 uint k=p.x+1920*p.y;
 dst.Store2(offsetZ+8*k,uint2(dep.x|(dep.y<<16),dep.z|(dep.w<<16)));
 dst.Store(offsetID+4*k,tag.x|(tag.y<<8)|(tag.z<<16)|(tag.w<<24));
}
