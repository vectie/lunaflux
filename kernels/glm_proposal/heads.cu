// Offline sm_121a module. Every entry point takes device addresses only.
// One controller per request: previous target row count, absolute start,
// next input token, draft width, then one successor id per committed row.
#include <cuda_bf16.h>
#include <cuda_fp8.h>
using B = __nv_bfloat16;
#define K extern "C" __global__ void
__device__ float f(B x){return __bfloat162float(x);}
__device__ B b(float x){return __float2bfloat16(x);}
__device__ float sum32(float x){
  for(int i=16;i;i/=2)x+=__shfl_xor_sync(0xffffffff,x,i);
  return x;
}
__device__ float total(float v){
  __shared__ float lanes[8];
  int i=threadIdx.x;
  v=sum32(v);
  if(!(i%32))lanes[i/32]=v;
  __syncthreads();
  float t=sum32(i%32<blockDim.x/32?lanes[i%32]:0.f);
  __syncthreads();
  return t;
}
// Mean over hyperconnection streams, with a separate output slice per tap.
K lf_tap(const B*x,B*out,const int*counts){
  int r=blockIdx.y,i=blockIdx.x*256+threadIdx.x;
  if(r>=counts[3])return;
  x+=r*16384+i;
  out[r*20480+i]=b(.25f*(f(x[0])+f(x[4096])+f(x[8192])+f(x[12288])));
}
#define MAT(N) K lf_mv##N(const B*w,const B*x,B*y,const int*c){ \
 int k=blockIdx.x*8+threadIdx.x/32,r=blockIdx.y; \
 if(gridDim.y==32 && r>=c[0])return; \
 float v=0; \
 for(int j=threadIdx.x%32;j<N;j+=32)v=fmaf(f(w[k*N+j]),f(x[r*N+j]),v); \
 v=sum32(v);if(!(threadIdx.x%32))y[r*gridDim.x*8+k]=b(v); }
MAT(512)
MAT(1024)
MAT(1536)
MAT(2048)
MAT(4096)
MAT(8192)
MAT(12288)
MAT(16384)
MAT(20480)
// MTP consumes one or two rows on decode and at most 32 on prefill.
// Keep the original lane sequence and FMA order. Pair adjacent rows
// inside a warp so a partial final pair never reads padding.
template<int N>
__device__ void ingest(const B*w,const B*x,B*y,int rows){
  const int lane=threadIdx.x%32,k=blockIdx.x*8+threadIdx.x/32;
  for(int r=0;r<rows;r+=2){
    float first=0,second=0;
    const bool paired=r+1<rows;
    #pragma unroll 4
    for(int j=lane;j<N;j+=32){
      const float weight=f(w[k*N+j]);
      first=fmaf(weight,f(x[r*N+j]),first);
      if(paired)second=fmaf(weight,f(x[(r+1)*N+j]),second);
    }
    first=sum32(first);
    if(paired)second=sum32(second);
    if(lane==0){
      y[r*gridDim.x*8+k]=b(first);
      if(paired)y[(r+1)*gridDim.x*8+k]=b(second);
    }
  }
}
#define INGEST(N) K lf_ingest##N(const B*w,const B*x,B*y,const int*c){ingest<N>(w,x,y,c[0]);}
INGEST(512)
INGEST(4096)
INGEST(8192)
template<int N>
__device__ void norm(const B*x,const B*w,B*y){
  float s=0;
  for(int j=threadIdx.x;j<N;j+=256)s+=f(x[j])*f(x[j]);
  float a=rsqrtf(total(s)/N+1e-5f);
  for(int j=threadIdx.x;j<N;j+=256)y[j]=b(f(x[j])*a*f(w[j]));
}
#define NORM(N) K lf_rms##N(const B*x,const B*w,B*y,const int*c){ \
 int r=blockIdx.x;if(gridDim.x==32 && r>=c[0])return;norm<N>(x+r*N,w,y+r*N); }
NORM(4096)
NORM(1536)
NORM(512)
K lf_gate(B*g,const B*u){
  int i=(blockIdx.y*gridDim.x+blockIdx.x)*256+threadIdx.x;
  float x=f(g[i]);
  g[i]=b(f(b(x/(1.f+expf(-x))))*f(u[i]));
}
// Optional draft-only INT8. The target still uses the original BF16 table.
// Each vocabulary row has an independent symmetric scale. Packing runs once.
K lf_pack_vocab8(const B*lo,const B*hi,signed char*packed,float*scale){
  int row=blockIdx.x,t=threadIdx.x;
  const B*w=row<77440?lo+row*4096:hi+(row-77440)*4096;
  float peak=0.f;
  for(int j=t;j<4096;j+=256)peak=fmaxf(peak,fabsf(f(w[j])));
  __shared__ float p[256];
  p[t]=peak;
  __syncthreads();
  for(int i=128;i;i/=2){
    if(t<i)p[t]=fmaxf(p[t],p[t+i]);
    __syncthreads();
  }
  float s=p[0]>0.f?p[0]/127.f:1.f;
  if(!t)scale[row]=s;
  for(int j=t;j<4096;j+=256)
    packed[row*4096+j]=(signed char)__float2int_rn(f(w[j])/s);
}
K lf_vocab8(const B*x,const char4*w,const float*scale,float*logits,const int*c){
  if(c[3]<=0)return;
  int lane=threadIdx.x%32,row=blockIdx.x*8+threadIdx.x/32;
  float v=0.f;
  #pragma unroll 8
  for(int j=lane;j<1024;j+=32){
    char4 a=w[row*1024+j];
    v=fmaf(f(x[j*4]),float(a.x),v);
    v=fmaf(f(x[j*4+1]),float(a.y),v);
    v=fmaf(f(x[j*4+2]),float(a.z),v);
    v=fmaf(f(x[j*4+3]),float(a.w),v);
  }
  v=sum32(v);
  if(!lane)logits[row]=v*scale[row];
}
// Use both BF16 vocabulary halves. Leave the target sampler and RNG alone.
K lf_vocab(const B*x,const B*lo,const B*hi,float*logits,const int*c){
  int r=blockIdx.y,i=blockIdx.x*8+threadIdx.x/32;
  if(r>=c[3])return;
  const B*w=i<77440?lo+i*4096:hi+(i-77440)*4096;
  float v=0;
  #pragma unroll 8
  for(int j=threadIdx.x%32;j<4096;j+=32)v+=f(w[j])*f(x[r*4096+j]);
  v=sum32(v);
  if(!(threadIdx.x%32))logits[r*154880+i]=v;
}
__device__ void max_pair(float &v,int &id,float *a,int *k){
  int t=threadIdx.x;
  a[t]=v;k[t]=id;
  __syncthreads();
  for(int i=128;i;i/=2){
    if(t<i && (a[t+i]>a[t] || (a[t+i]==a[t] && k[t+i]<k[t]))){
      a[t]=a[t+i];k[t]=k[t+i];
    }
    __syncthreads();
  }
  v=a[0];id=k[0];
  __syncthreads();
}
// Each rank quantizes its own contiguous target half at startup. One
// scale/bias pair per 64 columns. Lanes read consecutive 8-element words.
K lf_pack_vocab4(const B*w,unsigned*words,__nv_bfloat162*params){
  const int row=blockIdx.x, lane=threadIdx.x%32;
  for(int group=threadIdx.x/32;group<64;group+=8){
    int base=row*4096+group*64;
    float x=f(w[base+lane]), y=f(w[base+lane+32]);
    float lo=fminf(x,y), hi=fmaxf(x,y);
    for(int s=16;s;s/=2){
      lo=fminf(lo,__shfl_xor_sync(0xffffffff,lo,s));
      hi=fmaxf(hi,__shfl_xor_sync(0xffffffff,hi,s));
    }
    const float step=f(b((hi-lo)/15.f));
    if(!lane)params[row*64+group]=__floats2bfloat162_rn(step,lo);
    if(lane<8){
      unsigned word=0;
      #pragma unroll
      for(int i=0;i<8;i++){
        float v=f(w[base+lane*8+i]);
        int q=step>0.f?__float2int_rn((v-lo)/step):0;
        word|=unsigned(max(0,min(15,q)))<<(4*i);
      }
      words[row*512+group*8+lane]=word;
    }
  }
}
K lf_vocab4(const B*x,const unsigned*words,const __nv_bfloat162*params,float*logits){
  int row=blockIdx.x*8+threadIdx.x/32,lane=threadIdx.x%32;
  float v=0.f;
  #pragma unroll 4
  for(int j=lane;j<512;j+=32){
    unsigned w=words[row*512+j];
    float2 ab=__bfloat1622float2(params[row*64+j/8]);
#ifdef LF_Q4_VECTOR_INPUT
    // The sharded input is an aligned 4096-element device row. Keep the
    // original lane ownership, FMA order and tie-breaking exactly.
    uint4 row8=reinterpret_cast<const uint4*>(x)[j];
    unsigned pairs[4]={row8.x,row8.y,row8.z,row8.w};
    #pragma unroll
    for(int i=0;i<8;i++){
      B xi=__ushort_as_bfloat16((unsigned short)(pairs[i/2]>>(16*(i%2))));
      v=fmaf(f(xi),fmaf(float((w>>(i*4))&15),ab.x,ab.y),v);
    }
#else
    #pragma unroll
    for(int i=0;i<8;i++)
      v=fmaf(f(x[j*8+i]),fmaf(float((w>>(i*4))&15),ab.x,ab.y),v);
#endif
  }
  v=sum32(v);
  if(!lane)logits[row]=v;
}
K lf_shard_blocks(const float*logits,int*ids){
  __shared__ float a[256];__shared__ int k[256];
  float v=-INFINITY;int id=77440;
  for(int j=blockIdx.x*256+threadIdx.x;j<77440;j+=65536){
    if(isfinite(logits[j])&&logits[j]>v){v=logits[j];id=j;}
  }
  max_pair(v,id,a,k);
  if(!threadIdx.x)ids[blockIdx.x]=id;
}
K lf_shard_best(const float*logits,const int*ids,unsigned*out){
  __shared__ float a[256];__shared__ int k[256];
  int id=ids[threadIdx.x];
  float v=id<77440?logits[id]:-INFINITY;
  max_pair(v,id,a,k);
  if(!threadIdx.x){
    unsigned bits=__float_as_uint(v==0.f?0.f:v);
    out[0]=bits&0x80000000u?~bits:bits^0x80000000u;
    out[1]=id;
  }
}
K lf_best(float*logits,int*ids,float*values,const int*c){
  int r=blockIdx.y;
  if(r>=c[3])return;
  __shared__ float a[256];__shared__ int k[256];
  logits+=r*154880;
  for(int j=0;j<(gridDim.y==1?1:16);j++){
    float v=-INFINITY;int id=154880;
    for(int i=threadIdx.x;i<154880;i+=256)if(logits[i]>v){v=logits[i];id=i;}
    max_pair(v,id,a,k);
    if(!threadIdx.x){
      ids[r*16+j]=id;values[r*16+j]=v;
      if(id<154880)logits[id]=-INFINITY;
    }
    __syncthreads();
  }
}
K lf_mask(const B*embedding,B*x,const int*c){
  int i=blockIdx.x*256+threadIdx.x,r=blockIdx.y;
  x[r*4096+i]=embedding[(r?154856:c[2])*4096+i];
}
template<bool add>
__device__ void conv(const B*z,const B*d,const B*w,B*y){
  int r=blockIdx.y,i=blockIdx.x*256+threadIdx.x,j=4096*r+i;
  d+=1024*r+512*add+i/16;
  float v=(f(w[i])+f(d[0]))*f(z[j]);
  if(r)v+=(f(w[i+4096])+f(d[256]))*f(z[j-4096]);
  y[j]=add?b(f(y[j])+f(b(v))):b(v);
}
K lf_pre(const B*z,const B*d,const B*w,B*y){conv<false>(z,d,w,y);}
K lf_post(const B*z,const B*d,const B*w,B*y){conv<true>(z,d,w,y);}
__device__ void rotate(const B*x,const B*w,int pos,B*out){
  int i=threadIdx.x;
  float u=f(x[i]),v=f(x[i+64]);
  float a=rsqrtf(total(u*u+v*v)/128+1e-5f);
  float s,co;sincosf(pos*powf(10000.f,-i/64.f),&s,&co);
  u*=a*f(w[i]);v*=a*f(w[i+64]);
  out[i]=b(u*co-v*s);out[i+64]=b(u*s+v*co);
}
K lf_remember(const B*k,const B*v,const B*w,B*ring,const int*c){
  int r=blockIdx.y,h=blockIdx.x,p=c[1]+r;
  if(r>=c[0])return;
  int j=r*1024+h*128;
  B*dst=ring+(p%2048)*1024+h*128;
  rotate(k+j,w,p,dst);
  for(int i=threadIdx.x;i<128;i+=64)dst[2048*1024+i]=v[j+i];
}
K lf_rotate(B*x,const B*w,const int*c){
  int r=blockIdx.y;
  B*p=x+(r*gridDim.x+blockIdx.x)*128;
  rotate(p,w,c[0]+c[1]+r,p);
}
// One warp per query head. The mask block attends bidirectionally, but only
// to the causal committed prefix in the rolling context cache.
K lf_flash(const B*q,const B*k,const B*v,const B*ring,B*y,const int*c){
  int r=blockIdx.y,h=blockIdx.x,j=threadIdx.x;
  int end=c[1]+c[0],lo=max(0,end+r-2047);
  int base=(r*32+h)*128+j;
  float m=-INFINITY,z=0,t[4]={};
  for(int p=lo;p<end+8;p++){
    int col=(p<end?p%2048:p-end)*1024+h/4*128+j;
    const B*key=p<end?ring:k;
    const B*val=p<end?ring+2048*1024:v;
    float dot=0;
    for(int i=0;i<4;i++)dot+=f(q[base+i*32])*f(key[col+i*32]);
    float score=sum32(dot)*0.08838834765f;
    float a=fmaxf(score,m),scale=expf(m-a),w=expf(score-a);
    for(int i=0;i<4;i++)t[i]=scale*t[i]+w*f(val[col+i*32]);
    z=z*scale+w;m=a;
  }
  for(int i=0;i<4;i++)y[base+i*32]=b(t[i]/z);
}
K lf_select(const int*ids,const float*values,const B*g,const B*pred,const B*succ,int*out,const int*c){
  int i=threadIdx.x,prev=c[2];
  for(int r=0;r<c[3];r++){
    float high=-INFINITY;int best=-1;
    for(int j=16*r;j<16*(r+1);j++){
      int id=ids[j];
      if(id<0||id>=154880)continue;
      float s=values[j]+total(f(g[r*256+i])*f(pred[prev*256+i])*f(succ[id*256+i]));
      if(s>high){high=s;best=id;}
    }
    if(!i)out[r]=best;
    if(best<0)return;
    prev=best;
  }
}
// Native next-token layer. Its cache is indexed by absolute *target* row.
// The assignment for row t uses hidden[t] and the committed token at t+1.
K lf_mtp_pair(const B*res,const B*normw,const B*table,const B*en,const B*hn,B*pair,const int*c,const B*prev){
  int r=blockIdx.x,i=threadIdx.x;
  if(r>=c[0])return;
  res+=r*16384;
  B*y=pair+r*8192;
  for(int j=i;j<4096;j+=256){
    y[4096+j]=c[36]?prev[j]:b(.25f*(f(res[j])+f(res[j+4096])+f(res[j+8192])+f(res[j+12288])));
    y[j]=(c[1]+r)?table[c[4+r]*4096+j]:b(0);
  }
  __syncthreads();
  norm<4096>(y,en,y);
  if(!c[36])norm<4096>(y+4096,normw,y+4096);
  norm<4096>(y+4096,hn,y+4096);
}
K lf_store(const B*kv,B*cache,const int*c){
  int r=blockIdx.y,j=blockIdx.x*256+threadIdx.x;
  if(r<c[0])cache[(c[1]+r)*32768+j]=kv[r*32768+j];
}
K lf_last(const B*x,B*y,const int*c){
  int j=blockIdx.x*256+threadIdx.x;
  y[j]=x[4096*(c[0]-1)+j];
}
// Before the first possible sparse eviction every causal key participates.
// The controller falls back at that boundary, never discarding old keys.
K lf_mla(const B*q,const B*cache,B*y,const int*c){
  int h=blockIdx.x,i=threadIdx.x;
  float m=-INFINITY,s=0,z=0;
  __shared__ float score[2048];
  for(int p=i/32;p<c[0]+c[1];p+=8){
    float d=0;
    for(int j=i%32;j<256;j+=32)d+=f(q[h*256+j])*f(cache[p*32768+h*512+j]);
    d=sum32(d);
    if(!(i%32))score[p]=d/16.f;
  }
  __syncthreads();
  for(int p=0;p<c[0]+c[1];p++)m=fmaxf(m,score[p]);
  for(int p=0;p<c[0]+c[1];p++){
    float w=expf(score[p]-m);
    z+=w*f(cache[p*32768+h*512+256+i]);
    s+=w;
  }
  y[h*256+i]=b(z/s);
}
K lf_add(B*x,const B*y){
  int j=blockIdx.x*256+threadIdx.x;
  x[j]=b(f(x[j])+f(y[j]));
}
// Keep ties stable by vocabulary id, just like lf_best. Only the
// proposal changes. Every returned position is sampled by the target.
K lf_mtp_blocks(const float*logits,int*winners){
  __shared__ float a[256];__shared__ int k[256];
  float v=-INFINITY;int id=154880;
  for(int j=blockIdx.x*256+threadIdx.x;j<154880;j+=gridDim.x*256)
    if(logits[j]>v){v=logits[j];id=j;}
  max_pair(v,id,a,k);
  if(!threadIdx.x)winners[blockIdx.x]=id;
}
K lf_mtp_next(const float*logits,const int*winners,int*out,int*c){
  __shared__ float a[256];__shared__ int k[256];
  int id=winners[threadIdx.x];
  float v=id<154880?logits[id]:-INFINITY;
  max_pair(v,id,a,k);
  if(!threadIdx.x){
    out[c[36]++]=id;
    c[1]+=c[0];c[0]=1;
    // Invalid logits are rejected on host. Never dereference a sentinel.
    c[4]=id<154880?id:0;
  }
}
K lf_route(const B*g,const float*bias,int*ids,float*mix){
  __shared__ float a[256];__shared__ int k[256];
  __shared__ float raw[288],score[288];
  int t=threadIdx.x;
  for(int e=t;e<288;e+=256){
    raw[e]=1.f/(1.f+expf(-f(g[e])));
    score[e]=raw[e]+bias[e];
  }
  __syncthreads();
  float sum=0;
  for(int i=0;i<8;i++){
    int id=t;
    if(t<32 && score[t+256]>score[t])id+=256;
    float v=score[id];
    max_pair(v,id,a,k);
    if(!t){
      ids[i]=id;mix[i]=raw[id];sum+=raw[id];score[id]=-INFINITY;
    }
    __syncthreads();
  }
  if(!t)for(int i=0;i<8;i++)mix[i]*=2.5f/sum;
}
// Expert-major [down,gate,up], raw E2M1 pairs and unmodified E4M3 block scales.
template<int N,int P>
__device__ void expert(const unsigned char*w,const __nv_fp8_e4m3*scale,const float*global,
                      const int*ids,const B*x,B*y){
  int k=blockIdx.x*8+threadIdx.x/32,r=blockIdx.y,e=3*ids[r]+P;
  long long offset=8388608LL*e+k*N;
  if(P==0)x+=r*N;
  float v=0;
  for(int j=threadIdx.x%32*2;j<N;j+=64){
    int u=w[(offset+j)/2];
    float a=float(scale[(offset+j)/16]);
    float lut[8]={0,.5f,1,1.5f,2,3,4,6};
    v+=a*((u&8?-1.f:1.f)*lut[u&7]*f(x[j])+(u&128?-1.f:1.f)*lut[(u>>4)&7]*f(x[j+1]));
  }
  v=sum32(v);
  if(!(threadIdx.x%32))y[r*8*gridDim.x+k]=b(v*global[e]);
}
#define EXPERT(P,N) K lf_expert##P(const unsigned char*w,const __nv_fp8_e4m3*s,const float*g,const int*ids,const B*x,B*y){expert<N,P>(w,s,g,ids,x,y);}
EXPERT(0,2048)
EXPERT(1,4096)
EXPERT(2,4096)
// One warp owns both dots for the same output. Preserve both BF16
// roundings, the FP4 pair fold and the lane reduction before SiLU.
K lf_expert_gate_up(const unsigned char*w,const __nv_fp8_e4m3*s,const float*g,
                    const int*ids,const B*x,B*y){
  int col=blockIdx.x*8+threadIdx.x/32,r=blockIdx.y,e=3*ids[r]+1;
  long long offset=8388608LL*e+col*4096;
  float acc[2]={};
  const float lut[8]={0,.5f,1,1.5f,2,3,4,6};
  for(int j=threadIdx.x%32*2;j<4096;j+=64){
    float x0=f(x[j]),x1=f(x[j+1]);
    #pragma unroll
    for(int p=0;p<2;p++){
      long long q=offset+j+8388608LL*p;
      int u=w[q/2];float a=float(s[q/16]);
      acc[p]+=a*((u&8?-1.f:1.f)*lut[u&7]*x0+(u&128?-1.f:1.f)*lut[(u>>4)&7]*x1);
    }
  }
  float gate=f(b(sum32(acc[0])*g[e])),up=f(b(sum32(acc[1])*g[e+1]));
  if(!(threadIdx.x%32))y[r*2048+col]=b(f(b(gate/(1.f+expf(-gate))))*up);
}
K lf_merge(B*x,const B*shared,const B*partial,const float*mix){
  int i=blockIdx.x*256+threadIdx.x;
  float t=f(shared[i]);
  for(int k=0;k<8;k++)t+=mix[k]*f(partial[4096*k+i]);
  x[i]=b(f(x[i])+t);
}
