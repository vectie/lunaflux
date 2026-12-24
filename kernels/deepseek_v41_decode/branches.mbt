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
    $|// L2-coherent GPU-scope float load (bypasses L1 without emitting system-scope LDG.E.STRONG.SYS).
    $|__device__ __forceinline__ float ld_cg(const float* p){
    $|  float v;
    $|  asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p));
    $|  return v;
    $|}
    $|__device__ __forceinline__ uint4 ld_cg_u4(const uint4* p){
    $|  uint4 v;
    $|  asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "l"(p));
    $|  return v;
    $|}
    $|// W2 trellises are sharded along K. SU retains both 1152-channel halves.
    $|// Clip before SwiGLU, round the product to BF16 before the SU scale.
    $|__device__ __forceinline__ float down_input(B gate,B up,__half su){
    $|  float g=fminf(10.f,float(gate));
    $|  float u=fminf(10.f,fmaxf(-10.f,float(up)));
    $|  return float(B(g*sig(g)*u))*float(su);
    $|}
    $|__device__ bool visual_row(const int* t){return (t[4*blockIdx.y]&0xfffff)==129280;}
    $|OP embed(const int* t,const B* emb,B* x,float* prior,const B* visual){
    $|  bool image=visual_row(t);
    $|  x+=blockIdx.y*4*H;prior+=blockIdx.y*25;t+=blockIdx.y*4;
    $|  int i=blockIdx.x*256+threadIdx.x;
    $|  if(i<4*H)x[i]=image?visual[blockIdx.y*H+i%H]:emb[(long long)(t[0]&0xfffff)*H+i%H];
    $|  if(i<4)prior[i]=i==0;
    $|}
    $|// The pre coefficients for the collapse belong to the preceding site.
    $|OP collapse(const B* x,const float* prior,const B* norm,B* y){
    $|  x+=(long long)blockIdx.y*4*H;prior+=blockIdx.y*25;y+=(long long)blockIdx.y*H;
    $|  float p0=prior[0],p1=prior[1],p2=prior[2],p3=prior[3];
    $|  float s=0.f;
    $|  const uint4* x0=reinterpret_cast<const uint4*>(x);
    $|  const uint4* x1=reinterpret_cast<const uint4*>(x+H);
    $|  const uint4* x2=reinterpret_cast<const uint4*>(x+2*H);
    $|  const uint4* x3=reinterpret_cast<const uint4*>(x+3*H);
    $|  uint4* yv=reinterpret_cast<uint4*>(y);
    $|  uint4 buf[3];
    $|  #pragma unroll
    $|  for(int k=0;k<3;k++){
    $|    int i=threadIdx.x+k*256;
    $|    if(i<H/8){
    $|      uint4 a0=__ldg(x0+i),a1=__ldg(x1+i),a2=__ldg(x2+i),a3=__ldg(x3+i);
    $|      const B* b0=reinterpret_cast<const B*>(&a0);
    $|      const B* b1=reinterpret_cast<const B*>(&a1);
    $|      const B* b2=reinterpret_cast<const B*>(&a2);
    $|      const B* b3=reinterpret_cast<const B*>(&a3);
    $|      uint4 out;
    $|      B* ob=reinterpret_cast<B*>(&out);
    $|      #pragma unroll
    $|      for(int q=0;q<8;q++){
    $|        float t=p0*float(b0[q])+p1*float(b1[q])+p2*float(b2[q])+p3*float(b3[q]);
    $|        ob[q]=B(t);
    $|        float u=float(ob[q]);
    $|        s+=u*u;
    $|      }
    $|      buf[k]=out;
    $|    }
    $|  }
    $|  float inv=rsqrtf(sum256(s)/H+1.e-20f);
    $|  const uint4* nv=reinterpret_cast<const uint4*>(norm);
    $|  #pragma unroll
    $|  for(int k=0;k<3;k++){
    $|    int i=threadIdx.x+k*256;
    $|    if(i<H/8){
    $|      uint4 cur=buf[k], nw=__ldg(nv+i);
    $|      B* cb=reinterpret_cast<B*>(&cur);
    $|      const B* nb=reinterpret_cast<const B*>(&nw);
    $|      #pragma unroll
    $|      for(int q=0;q<8;q++)cb[q]=B(float(cb[q])*inv*float(nb[q]));
    $|      yv[i]=cur;
    $|    }
    $|  }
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
    $|OP mix_logits_n(const B* x,const float* fn,float* p,const int* tok){
    $|  int total_rows=tok[3];
    $|  int j=blockIdx.x;
    $|  const float4* fv=reinterpret_cast<const float4*>(fn+j*(4*H));
    $|  for(int base=0;base<total_rows;base+=8){
    $|    int rows=min(8,total_rows-base);
    $|    float v0=0.f,v1=0.f,v2=0.f,v3=0.f,v4=0.f,v5=0.f,v6=0.f,v7=0.f;
    $|    for(int i=threadIdx.x;i<(4*H)/4;i+=blockDim.x){
    $|      float4 f=(j==24)?make_float4(0.f,0.f,0.f,0.f):__ldg(fv+i);
    $|      auto acc=[&](int r,float& v){
    $|        uint2 xb=__ldg(reinterpret_cast<const uint2*>(x+(long long)(base+r)*4*H)+i);
    $|        const B* b=reinterpret_cast<const B*>(&xb);
    $|        float u0=float(b[0]),u1=float(b[1]),u2=float(b[2]),u3=float(b[3]);
    $|        if(j==24)v+=u0*u0+u1*u1+u2*u2+u3*u3;
    $|        else v+=u0*f.x+u1*f.y+u2*f.z+u3*f.w;
    $|      };
    $|      acc(0,v0);
    $|      if(rows>1)acc(1,v1);if(rows>2)acc(2,v2);if(rows>3)acc(3,v3);
    $|      if(rows>4)acc(4,v4);if(rows>5)acc(5,v5);if(rows>6)acc(6,v6);if(rows>7)acc(7,v7);
    $|    }
    $|    auto put=[&](int r,float v){v=sum256(v);if(!threadIdx.x)p[(base+r)*25+j]=v;};
    $|    put(0,v0);
    $|    if(rows>1)put(1,v1);if(rows>2)put(2,v2);if(rows>3)put(3,v3);
    $|    if(rows>4)put(4,v4);if(rows>5)put(5,v5);if(rows>6)put(6,v6);if(rows>7)put(7,v7);
    $|  }
    $|}
    $|// Split-K=2 mix_logits (50 CTAs = 100% of 48 SMs) + fused merge in mix_split2.
    $|OP mix_logits_split2(const B* x,const float* fn,float* p_tmp,const int* tok){
    $|  int total_rows=tok[3];
    $|  int j=blockIdx.x, part=blockIdx.y;
    $|  int half=(4*H)/8; // 2560 float4s per half
    $|  int start=part*half, end=start+half;
    $|  const float4* fv=reinterpret_cast<const float4*>(fn+j*(4*H));
    $|  float v0=0.f,v1=0.f,v2=0.f,v3=0.f,v4=0.f,v5=0.f;
    $|  for(int i=start+threadIdx.x;i<end;i+=blockDim.x){
    $|    float4 f=(j==24)?make_float4(0.f,0.f,0.f,0.f):__ldg(fv+i);
    $|    auto acc=[&](int r,float& v){
    $|      uint2 xb=__ldg(reinterpret_cast<const uint2*>(x+(long long)r*4*H)+i);
    $|      const B* b=reinterpret_cast<const B*>(&xb);
    $|      float u0=float(b[0]),u1=float(b[1]),u2=float(b[2]),u3=float(b[3]);
    $|      if(j==24)v+=u0*u0+u1*u1+u2*u2+u3*u3;
    $|      else v+=u0*f.x+u1*f.y+u2*f.z+u3*f.w;
    $|    };
    $|    acc(0,v0);
    $|    if(total_rows>1)acc(1,v1);if(total_rows>2)acc(2,v2);
    $|    if(total_rows>3)acc(3,v3);if(total_rows>4)acc(4,v4);if(total_rows>5)acc(5,v5);
    $|  }
    $|  float* dst=p_tmp+part*(6*25);
    $|  auto put=[&](int r,float v){v=sum256(v);if(!threadIdx.x)dst[r*25+j]=v;};
    $|  put(0,v0);
    $|  if(total_rows>1)put(1,v1);if(total_rows>2)put(2,v2);
    $|  if(total_rows>3)put(3,v3);if(total_rows>4)put(4,v4);if(total_rows>5)put(5,v5);
    $|}
    $|OP mix_split2(const float* base,const float* scale,const float* p_tmp,float* p){
    $|  int r=blockIdx.y;
    $|  p+=r*25;
    $|  int lane=threadIdx.x;if(lane>=32)return;
    $|  if(lane<25)p[lane]=p_tmp[r*25+lane]+p_tmp[(6+r)*25+lane];
    $|  __syncwarp();
    $|  float inv=rsqrtf(p[24]/(4*H)+1.e-20f);
    $|  if(lane<24){int j=lane;
    $|    float z=p[j]*inv*scale[j<4?0:j<8?1:2]+base[j];
    $|    p[j]=j<4?sig(z)+1.e-6f:j<8?2*sig(z):z;
    $|  }
    $|  __syncwarp();
    $|  if(lane>=16)return;
    $|  int row=lane&12, col=lane&3;
    $|  float v=p[8+lane],peak=-INFINITY;
    $|  #pragma unroll
    $|  for(int j=0;j<4;j++)peak=fmaxf(peak,__shfl_sync(65535,v,row+j));
    $|  v=expf(v-peak);
    $|  float sum=0.f;
    $|  #pragma unroll
    $|  for(int j=0;j<4;j++)sum+=__shfl_sync(65535,v,row+j);
    $|  v=v/sum+1.e-6f;
    $|  #pragma unroll 2
    $|  for(int k=0;k<39;k++){
    $|    float den=1.e-6f;
    $|    #pragma unroll
    $|    for(int j=0;j<4;j++)den+=__shfl_sync(65535,v,(k&1)?row+j:col+4*j);
    $|    v/=den;
    $|  }
    $|  p[8+lane]=v;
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
    $|  // The 4x4 matrix fits in half a warp. Use the same left-to-right
    $|  // additions on every lane as the original serial Sinkhorn reduction.
    $|  if(lane>=16)return;
    $|  int row=lane&12, col=lane&3;
    $|  float v=p[8+lane],peak=-INFINITY;
    $|  #pragma unroll
    $|  for(int j=0;j<4;j++)peak=fmaxf(peak,__shfl_sync(65535,v,row+j));
    $|  v=expf(v-peak);
    $|  float sum=0.f;
    $|  #pragma unroll
    $|  for(int j=0;j<4;j++)sum+=__shfl_sync(65535,v,row+j);
    $|  v=v/sum+1.e-6f;
    $|  #pragma unroll 2
    $|  for(int k=0;k<39;k++){
    $|    float den=1.e-6f;
    $|    #pragma unroll
    $|    for(int j=0;j<4;j++)den+=__shfl_sync(65535,v,(k&1)?row+j:col+4*j);
    $|    v/=den;
    $|  }
    $|  p[8+lane]=v;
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
    $|__device__ __forceinline__ void scatter_column(B* x,const float* p,int i,float yi){
    $|  x+=blockIdx.y*4*H;p+=blockIdx.y*25;
    $|  float a[4];
    $|  #pragma unroll
    $|  for(int j=0;j<4;j++)a[j]=float(x[j*H+i]);
    $|  #pragma unroll
    $|  for(int j=0;j<4;j++){
    $|    float t=p[4+j]*yi;
    $|    #pragma unroll
    $|    for(int k=0;k<4;k++) t+=p[8+4*k+j]*a[k];
    $|    x[j*H+i]=B(t);
    $|  }
    $|}
    $|OP scatter_f32(B* x,const float* p,const float* y){
    $|  int i=blockIdx.x*256+threadIdx.x;if(i>=H)return;
    $|  scatter_column(x,p,i,y[blockIdx.y*H+i]);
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
    $|// Batched 8-row-per-weight-load f16mv for compressor/indexer projections (bit-exact with f16mv).
    $|OP f16mv_n(const B* x,const __half* w,B* y,const int* tok){
    $|  int total_rows=tok[3];
    $|  int m=blockIdx.x*8+threadIdx.x/32,k=gridDim.x==3200||gridDim.x==1600?6144:gridDim.x==16?512:H;
    $|  int n=gridDim.x*8;
    $|  const uint4* wv=reinterpret_cast<const uint4*>(w+(long long)m*k);
    $|  for(int base=0;base<total_rows;base+=8){
    $|    int rows=min(8,total_rows-base);
    $|    float v0=0.f,v1=0.f,v2=0.f,v3=0.f,v4=0.f,v5=0.f,v6=0.f,v7=0.f;
    $|    for(int i=threadIdx.x&31;i<k/8;i+=32){
    $|      uint4 wb=__ldg(wv+i);
    $|      const __half* wp=reinterpret_cast<const __half*>(&wb);
    $|      float wf[8];
    $|      #pragma unroll
    $|      for(int q=0;q<8;q++)wf[q]=float(wp[q]);
    $|      auto acc=[&](int r,float& v){
    $|        uint4 xb=__ldg(reinterpret_cast<const uint4*>(x+(long long)(base+r)*k)+i);
    $|        const B* xp=reinterpret_cast<const B*>(&xb);
    $|        #pragma unroll
    $|        for(int q=0;q<8;q++)v=fmaf(float(xp[q]),wf[q],v);
    $|      };
    $|      acc(0,v0);
    $|      if(rows>1)acc(1,v1);if(rows>2)acc(2,v2);if(rows>3)acc(3,v3);
    $|      if(rows>4)acc(4,v4);if(rows>5)acc(5,v5);if(rows>6)acc(6,v6);if(rows>7)acc(7,v7);
    $|    }
    $|    auto put=[&](int r,float v){
    $|      for(int j=16;j;j>>=1)v+=__shfl_xor_sync(0xffffffff,v,j);
    $|      if(!(threadIdx.x&31))y[(long long)(base+r)*n+m]=B(v);
    $|    };
    $|    put(0,v0);
    $|    if(rows>1)put(1,v1);if(rows>2)put(2,v2);if(rows>3)put(3,v3);
    $|    if(rows>4)put(4,v4);if(rows>5)put(5,v5);if(rows>6)put(6,v6);if(rows>7)put(7,v7);
    $|  }
    $|}
    $|// 96-CTA router (4 outputs/CTA, 128 threads = 2 CTAs/SM) with 2-deep L2::evict_first weight prefetch.
    $|OP f16mv_router_96(const B* x,const __half* w,float* y,const int* tok){
    $|  int total_rows=tok[3];
    $|  int m=blockIdx.x*4+(threadIdx.x>>5);
    $|  int lane=threadIdx.x&31;
    $|  const uint4* wv=reinterpret_cast<const uint4*>(w+(long long)m*H);
    $|  unsigned long long cold, hot;
    $|  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;":"=l"(cold));
    $|  asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;":"=l"(hot));
    $|  auto ld_w=[&](int idx){
    $|    uint4 v;
    $|    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3},[%4],%5;"
    $|      :"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"l"(wv+idx),"l"(cold));
    $|    return v;
    $|  };
    $|  auto ld_x=[&](int r,int idx){
    $|    uint4 v;
    $|    asm volatile("ld.global.nc.L2::cache_hint.v4.u32 {%0,%1,%2,%3},[%4],%5;"
    $|      :"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"l"(reinterpret_cast<const uint4*>(x+(long long)r*H)+idx),"l"(hot));
    $|    return v;
    $|  };
    $|  float v0=0.f,v1=0.f,v2=0.f,v3=0.f,v4=0.f,v5=0.f;
    $|  uint4 w_cur=ld_w(lane);
    $|  #pragma unroll 1
    $|  for(int i=lane;i<H/8;i+=32){
    $|    uint4 w_nxt;
    $|    if(i+32<H/8)w_nxt=ld_w(i+32);
    $|    const __half* wp=reinterpret_cast<const __half*>(&w_cur);
    $|    float wf[8];
    $|    #pragma unroll
    $|    for(int q=0;q<8;q++)wf[q]=float(wp[q]);
    $|    auto acc=[&](int r,float& v){
    $|      uint4 xb=ld_x(r,i);
    $|      const B* xp=reinterpret_cast<const B*>(&xb);
    $|      #pragma unroll
    $|      for(int q=0;q<8;q++)v=fmaf(float(xp[q]),wf[q],v);
    $|    };
    $|    acc(0,v0);
    $|    if(total_rows>1)acc(1,v1);if(total_rows>2)acc(2,v2);
    $|    if(total_rows>3)acc(3,v3);if(total_rows>4)acc(4,v4);if(total_rows>5)acc(5,v5);
    $|    w_cur=w_nxt;
    $|  }
    $|  auto put=[&](int r,float v){
    $|    for(int j=16;j;j>>=1)v+=__shfl_xor_sync(0xffffffff,v,j);
    $|    if(!lane)y[r*384+m]=v;
    $|  };
    $|  put(0,v0);
    $|  if(total_rows>1)put(1,v1);if(total_rows>2)put(2,v2);
    $|  if(total_rows>3)put(3,v3);if(total_rows>4)put(4,v4);if(total_rows>5)put(5,v5);
    $|}
    $|OP f16mv_router_n(const B* x,const __half* w,float* y,const int* tok){
    $|  int total_rows=tok[3];
    $|  int m=blockIdx.x*8+threadIdx.x/32;
    $|  const uint4* wv=reinterpret_cast<const uint4*>(w+(long long)m*H);
    $|  for(int base=0;base<total_rows;base+=16){
    $|    int rows=min(16,total_rows-base);
    $|    float v[16]={};
    $|    for(int i=threadIdx.x&31;i<H/8;i+=32){
    $|      uint4 wb=__ldg(wv+i);
    $|      const __half* wp=reinterpret_cast<const __half*>(&wb);
    $|      float wf[8];
    $|      #pragma unroll
    $|      for(int q=0;q<8;q++)wf[q]=float(wp[q]);
    $|      for(int r=0;r<rows;r++){
    $|        uint4 xb=__ldg(reinterpret_cast<const uint4*>(x+(long long)(base+r)*H)+i);
    $|        const B* xp=reinterpret_cast<const B*>(&xb);
    $|        float acc=v[r];
    $|        #pragma unroll
    $|        for(int q=0;q<8;q++)acc=fmaf(float(xp[q]),wf[q],acc);
    $|        v[r]=acc;
    $|      }
    $|    }
    $|    for(int r=0;r<rows;r++){
    $|      float val=v[r];
    $|      for(int j=16;j;j>>=1)val+=__shfl_xor_sync(0xffffffff,val,j);
    $|      if(!(threadIdx.x&31))y[(base+r)*384+m]=val;
    $|    }
    $|  }
    $|}
    $|OP engram(B* stream,const B* kv,const B* q,const B* k,const int* t){
    $|  if(visual_row(t))return;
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
