// Linear HDR lighting, evaluated once per real frame.
Texture2D<float> depth:register(t0);
Texture2D<uint> paint:register(t1);
Texture2D<float> sunDepth:register(t2);
RWByteAddressBuffer outputFrame:register(u0);
cbuffer Params:register(b0){float4 X,Y,Z,PX,PY,PZ;float2 jitter;float2 pad;float4 SX,SY,SZ;}
static const uint N=1280*720;
static const float focal=640./.839099631;
float3 ray(float2 p){
 float2 q=(p+.5+jitter-float2(640,360))*float2(1,-1)/focal;
 return X.xyz*q.x+Y.xyz*q.y+Z.xyz;
}
float3 world(int2 p){
 return ray(p)*10/max(depth.Load(int3(clamp(p,int2(0,0),int2(1279,719)),0)),1e-6)
       -X.xyz*X.w-Y.xyz*Y.w-Z.xyz*Z.w;
}
float hash(float2 a){float3 p=frac(a.xyx*float3(.1031,.1030,.0973));p+=dot(p,p.yzx+33.33);return frac((p.x+p.y)*p.z);}
float noise(float2 p){
 float2 i=floor(p),f=frac(p);f=f*f*(3-2*f);
 return lerp(lerp(hash(i),hash(i+float2(1,0)),f.x),lerp(hash(i+float2(0,1)),hash(i+1),f.x),f.y);
}
float clouds(float2 p){return .53*noise(p)+.27*noise(2.13*p)+.13*noise(p*4.4)+.07*noise(p*9.1);}
float shadow(float3 p){
 float4 v=float4(p,1);
 float2 uv=float2(dot(SX,v),-dot(SY,v))*.5+.5;
 if(any(uv<0)||any(uv>1))return 1;
 int2 i=int2(uv*4096);float a=0;
 [unroll]for(int j=-1;j<=1;++j)[unroll]for(int k=-1;k<=1;++k)
 a+=sunDepth.Load(int3(i+int2(k,j),0)) < dot(SZ,v)+.00037;
 return a/9;
}
float3 sky(float3 r,float3 light){
 float d=length(r-light);
 float3 col=lerp(float3(3.7,1.03,.55),float3(.09,.28,.88),smoothstep(-.04,.47,r.y));
 float2 uv=r.xz/max(.045,r.y+.09);
 float cloud=smoothstep(.48,.72,clouds(uv*float2(1.3,3)))*smoothstep(.03,.16,r.y);
 col=lerp(col,float3(3.9,1.54,.91),cloud*.78);
 return col+float3(1,.53,.22)*(1.1/(.14+22*d*d)+55*(1-smoothstep(.042,.046,d)));
}
uint halves(float2 v){return f32tof16(v.x)|(f32tof16(v.y)<<16);}
[numthreads(8,8,1)]
void shade(uint3 tid:SV_DispatchThreadID){
 int2 p=tid.xy;uint i=p.y*1280+p.x;
 float d=depth.Load(int3(p,0));
 float3 v=world(p);float4 w=float4(v,1);
 float2 mv=float2(dot(w,PX),-dot(w,PY))*focal/max(1,dot(w,PZ))-(float2(p)+.5+jitter-float2(640,360));
 float3 L=normalize(SZ.xyz),r=normalize(ray(p)),c=sky(r,L);
 uint code=paint.Load(int3(p,0));uint id=code>>24;
 if(d>0){
 float3 a=world(p+int2(1,0))-v,b=v-world(p-int2(1,0)),e=world(p+int2(0,1))-v,f=v-world(p-int2(0,1));
 float3 cr=cross(dot(a,a)<dot(b,b)?a:b,dot(e,e)<dot(f,f)?e:f);
 float3 n=cr*rsqrt(max(1e-12,dot(cr,cr)));
 float ao=0;
 [unroll]for(int j=0;j<16;++j){
 float an=j*2.399963;int2 off=int2(round(float2(cos(an),sin(an))*(3+j*1.4)));
 float3 delta=world(p+off)-v;ao+=saturate(dot(n,delta)*rsqrt(.01+dot(delta,delta))-.04)*saturate(1-length(delta)/26);}
 float3 albedo=pow(float3(code&255,(code>>8)&255,(code>>16)&255)/255.,2.2);
 float direct=shadow(v+.13*n);
 float3 ambient=lerp(float3(.44,.24,.26),float3(.6,.83,1.35),saturate(.5+.5*n.y));
 c=albedo*(ambient*max(.25,1-.125*ao)+float3(4.6,2.15,.89)*direct*saturate(dot(n,L)));
 if(id==254)c=float3(12,3.4,.47);
 float fog=1-exp(-max(0,length(v+X.xyz*X.w+Y.xyz*Y.w+Z.xyz*Z.w)-100)*.0016);
 c=lerp(c,float3(.87,.56,.71),fog*.80);
 if(id==255){
 float t=clouds(v.xz*float2(.11,.52));
 float glint=pow(saturate(dot(reflect(r,float3(0,1,0)),L)),42);
 c=lerp(float3(.06,.21,.36),float3(.6,.38,.45),t)+float3(10,4.4,1.3)*glint*smoothstep(.4,.7,t);
 }
 }
 outputFrame.Store2(8*i,uint2(halves(c.rg),halves(float2(c.b,1))));
 outputFrame.Store(8*N+4*i,asuint(d));
 outputFrame.Store(12*N+4*i,halves(mv));
}
