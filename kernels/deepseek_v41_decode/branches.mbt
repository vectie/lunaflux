///|
fn branches() -> String {
  let code =
    $|#include <cuda_bf16.h>
    $|#include <cuda_fp16.h>
    $|#include <math.h>
    $|using B=__nv_bfloat16;
    $|#define OP extern "C" __global__ void
    $|#define FOR(i,n) for(int i=threadIdx.x;i<(n);i+=blockDim.x)
    $|constexpr int H=5120;
    $|__device__ float sum256(float x){
    $|  __shared__ float s[8];
    $|  int i=threadIdx.x;
    $|  for(int k=16;k;k>>=1)x+=__shfl_xor_sync(0xffffffff,x,k);
    $|  __syncthreads();
    $|  if(!(i&31))s[i>>5]=x;
    $|  __syncthreads();
    $|  float r=s[i&7];
    $|  for(int k=4;k;k>>=1)r+=__shfl_xor_sync(0xffffffff,r,k);
    $|  __syncthreads();
    $|  return r;
    $|}
    $|__device__ float sig(float x){ return 1.f/(1.f+expf(-x)); }
    $|OP embed(const int* t,const B* emb,B* x,float* prior){
    $|  x+=blockIdx.y*4*H;prior+=blockIdx.y*25;t+=blockIdx.y*4;
    $|  int i=blockIdx.x*256+threadIdx.x;
    $|  if(i<4*H)x[i]=emb[(long long)(t[0]&0xfffff)*H+i%H];
    $|  if(i<4)prior[i]=i==0;
    $|}
    $|// The pre coefficients for the collapse belong to the preceding site.
    $|OP collapse(const B* x,const float* prior,const B* norm,B* y){
    $|  x+=blockIdx.y*4*H;prior+=blockIdx.y*25;y+=blockIdx.y*H;
    $|  float s=0;
    $|  FOR(i,H){
    $|    float t=0;
    $|    for(int j=0;j<4;j++) t+=prior[j]*float(x[j*H+i]);
    $|    y[i]=B(t);t=float(y[i]);s+=t*t;
    $|  }
    $|  float inv=rsqrtf(sum256(s)/H+1.e-20f);
    $|  FOR(i,H)y[i]=B(float(y[i])*inv*float(norm[i]));
    $|}
    $|OP mix_logits(const B* x,const float* fn,float* p){
    $|  x+=blockIdx.y*4*H;p+=blockIdx.y*25;
    $|  int j=blockIdx.x;float v=0.f;
    $|  const uint2* xv=reinterpret_cast<const uint2*>(x);
    $|  const float4* fv=reinterpret_cast<const float4*>(fn+j*(4*H));
    $|  for(int i=threadIdx.x;i<(4*H)/4;i+=blockDim.x){
    $|    uint2 xb=__ldg(xv+i);
    $|    const B* b=reinterpret_cast<const B*>(&xb);
    $|    float u0=float(b[0]),u1=float(b[1]),u2=float(b[2]),u3=float(b[3]);
    $|    if(j==24){v+=u0*u0+u1*u1+u2*u2+u3*u3;}
    $|    else{float4 f=__ldg(fv+i);v+=u0*f.x+u1*f.y+u2*f.z+u3*f.w;}
    $|  }
    $|  v=sum256(v);if(!threadIdx.x)p[j]=v;
    $|}
    $|OP mix(const float* base,const float* scale,float* p){
    $|  p+=blockIdx.y*25;
    $|  int lane=threadIdx.x;if(lane>=32)return;
    $|  float inv=rsqrtf(p[24]/(4*H)+1.e-20f);
    $|  if(lane<24){int j=lane;
    $|    float z=p[j]*inv*scale[j<4?0:j<8?1:2]+base[j];
    $|    p[j]=j<4?sig(z)+1.e-6f:j<8?2*sig(z):z;
    $|  }
    $|  __syncwarp();
    $|  float *a=p+8;
    $|  if(lane<4){int i=lane;
    $|    float *r=a+4*i,m=-INFINITY,t=0.f;
    $|    for(int j=0;j<4;j++)m=fmaxf(m,r[j]);
    $|    for(int j=0;j<4;j++){r[j]=expf(r[j]-m);t+=r[j];}
    $|    for(int j=0;j<4;j++)r[j]=r[j]/t+1.e-6f;
    $|  }
    $|  for(int k=0;k<39;k++){
    $|    __syncwarp();if(lane>=4)continue;int i=lane;
    $|    int o=(k&1)?4*i:i,d=(k&1)?1:4;
    $|    float s=1.e-6f;for(int j=0;j<4;j++)s+=a[o+j*d];
    $|    for(int j=0;j<4;j++)a[o+j*d]/=s;
    $|  }
    $|}
    $|OP scatter(B* x,const float* p,const B* y){
    $|  x+=blockIdx.y*4*H;p+=blockIdx.y*25;y+=blockIdx.y*H;
    $|  int i=blockIdx.x*256+threadIdx.x;if(i>=H)return;
    $|  float a[4];
    $|  for(int j=0;j<4;j++)a[j]=float(x[j*H+i]);
    $|  for(int j=0;j<4;j++){
    $|    float t=p[4+j]*float(y[i]);
    $|    for(int k=0;k<4;k++) t+=p[8+4*k+j]*a[k];
    $|    x[j*H+i]=B(t);
    $|  }
    $|}
    $|OP scatter_f32(B* x,const float* p,const float* y){
    $|  x+=blockIdx.y*4*H;p+=blockIdx.y*25;y+=blockIdx.y*H;
    $|  int i=blockIdx.x*256+threadIdx.x;if(i>=H)return;
    $|  float a[4];
    $|  for(int j=0;j<4;j++)a[j]=float(x[j*H+i]);
    $|  float yi=y[i];
    $|  for(int j=0;j<4;j++){
    $|    float t=p[4+j]*yi;
    $|    for(int k=0;k<4;k++) t+=p[8+4*k+j]*a[k];
    $|    x[j*H+i]=B(t);
    $|  }
    $|}
    $|  OP f16mv(const B* x,const __half* w,B* y){
    $|  int m=blockIdx.x*8+threadIdx.x/32,k=gridDim.x==3200||gridDim.x==1600?6144:gridDim.x==16?512:H;
    $|  x+=blockIdx.y*k;y+=blockIdx.y*gridDim.x*8;
    $|  const uint4* xv=reinterpret_cast<const uint4*>(x);
    $|  const uint4* wv=reinterpret_cast<const uint4*>(w+(long long)m*k);
    $|  float v=0;
    $|  for(int i=threadIdx.x&31;i<k/8;i+=32){
    $|    uint4 xb=__ldg(xv+i), wb=__ldg(wv+i);
    $|    const B* xp=reinterpret_cast<const B*>(&xb);
    $|    const __half* wp=reinterpret_cast<const __half*>(&wb);
    $|    #pragma unroll
    $|    for(int q=0;q<8;q++) v=fmaf(float(xp[q]),float(wp[q]),v);
    $|  }
    $|  for(int j=16;j;j>>=1)v+=__shfl_xor_sync(0xffffffff,v,j);
    $|  if(!(threadIdx.x&31))y[m]=B(v);
    $|}
    $|OP engram(B* stream,const B* kv,const B* q,const B* k){
    $|  stream+=blockIdx.y*4*H;kv+=blockIdx.y*5*H;
    $|  int off=blockIdx.x*H;
    $|  float a=0,b=0,d=0;
    $|  FOR(i,H){
    $|    float u=float(stream[off+i]),v=float(kv[off+i]);
    $|    a+=u*u;b+=v*v;d+=(u*v)*(float(q[off+i])*float(k[off+i]));
    $|  }
    $|  a=sum256(a);b=sum256(b);d=sum256(d);
    $|  float z=d*rsqrtf(a/H+1e-20f)*rsqrtf(b/H+1e-20f)*rsqrtf((float)H);
    $|  float g=sig(copysignf(sqrtf(fmaxf(fabsf(z),1e-6f)),z));
    $|  FOR(i,H)stream[off+i]=B(float(stream[off+i])+g*float(kv[4*H+i]));
    $|}
  code
}
