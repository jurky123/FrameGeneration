// 1/4 and 3/4 query the exact 1/2 depth. Camera axes have forward +z.
cbuffer C:register(b0){ float2 unused;uint offZ,offI;float4 X,Y,Z,S,T,U; }
RWByteAddressBuffer buf:register(u0);
static const float f=960/.839099631;
static const uint P=1920*1080;
float2 locate(float2 p,float d,out float4 v){
 float2 q=(p+0.5-float2(960,540))*float2(1,-1)/f;
 v=float4(X.xyz*(d*q.x-X.w)+Y.xyz*(d*q.y-Y.w)+Z.xyz*(d-Z.w),1);
 return float2(959.5,539.5)+float2(dot(S,v),-dot(T,v))*f/max(.01,dot(U,v));
}
uint address(float2 a){uint2 b=(uint2)clamp(floor(a+.5),float2(0,0),float2(1919,1079));return b.x+1920*b.y;}
float readZ(float2 p){return f16tof32(buf.Load(24*P+8*address(p))&65535);}
[numthreads(16,8,1)]
void shift(uint3 p:SV_DispatchThreadID){
 uint k=p.x+1920*p.y;
 float4 pos;
 float2 uv=locate(p.xy,250,pos);
 float shiftZ=dot(U,pos)-250;
 float d=max(10,readZ(uv)-shiftZ);
 uv=locate(p.xy,d,pos);
 float dz=dot(U,pos)-d;
 uint a=address(uv);
 uint2 b=buf.Load2(24*P+8*a);
 float4 z=float4(f16tof32(b.x),f16tof32(b.x>>16),f16tof32(b.y),f16tof32(b.y>>16));
 uint4 h=f32tof16(clamp(z-dz,10,65504));
 buf.Store2(offZ+8*k,uint2(h.x|(h.y<<16),h.z|(h.w<<16)));
 buf.Store(offI+4*k,buf.Load(44*P+4*a));
}
