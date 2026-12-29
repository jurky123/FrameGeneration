// The same indexed triangles drive the light, the shaded key and visibility.
cbuffer Frame : register(b0) { float4 X,Y,Z; float2 jitter; uint low; uint shadow; }
struct Vertex {float3 position; uint paint;};
StructuredBuffer<Vertex> vertices : register(t3);
struct VSOut {float4 pos:SV_Position; nointerpolation uint paint:COLOR;};
VSOut vs(uint i:SV_VertexID){
 Vertex a=vertices[i]; float4 p=float4(a.position,1);
 float3 v=float3(dot(X,p),dot(Y,p),dot(Z,p));
 VSOut o;
 o.pos=shadow ? float4(v,1) : float4(v.xy*float2(1,16./9.)/.839099631+
                      jitter*float2(-2./1280,2./720)*v.z,10,v.z);
 o.paint=a.paint;return o;
}
uint ps(VSOut v):SV_Target{return low?v.paint:v.paint>>24;}
