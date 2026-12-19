///|
/// AOT-only F32-logit sampler with 1-kernel shared-memory top-p/top-k fast path.
/// Greedy rows and concentrated stochastic rows (<= 1024 candidates above max-14T)
/// finish inside `luna_full_sampling_init` in a single launch. Broad/uniform rows
/// write sentinel status -2 and fall back cleanly to the exact full bitonic sort.
pub fn source(program : @physical.FullVocabularySamplingProgram) -> String {
  let (vocabulary, padded, rows) = program.geometry()
  let offset = program.weight_offset_bytes()
  let prefix =
    $|#include <stdint.h>
    $|#include <math.h>
    $|#include <limits.h>
    $|#define V \{vocabulary}
    $|#define N \{padded}
    $|#define R \{rows}
    $|struct P { int mode, top_k; double temperature, top_p; uint64_t seed; int sample_index, flags; };
    $|static_assert(sizeof(P)==40, "sampling ABI");
    $|struct C { float value; int token; };
    $|static_assert(sizeof(C)==8, "candidate ABI");
    $|__device__ bool before(C a,C b) { return a.value>b.value || (a.value==b.value && a.token<b.token); }
    $|__device__ const P* parameters(const int* control) { return (const P*)(control+2); }
    $|__device__ uint64_t counter(uint64_t seed,int index) {
    $|  uint64_t v=seed+((uint64_t)index+1ULL)*0x9e3779b97f4a7c15ULL;
    $|  v=(v^(v>>30))*0xbf58476d1ce4e5b9ULL; v=(v^(v>>27))*0x94d049bb133111ebULL; v^=v>>31;
    $|  return v==0ULL?0x9e3779b97f4a7c15ULL:v;
    $|}
    $|extern "C" __global__ void luna_full_sampling_init(const int* control,const float* logits,void* workspace,int* results) {
    $|  int r=blockIdx.x,t=threadIdx.x; if(r>=control[0] || r>=R) return;
    $|  P p=parameters(control)[r];
    $|  bool bad=p.mode<0 || p.mode>1 || (p.mode==1 && (!(p.temperature>0.0) || !isfinite(p.temperature) || p.sample_index<0 || p.seed==0ULL || (p.flags&~3) || ((p.flags&1) && p.top_k<=0) || ((p.flags&2) && (!(p.top_p>0.0) || p.top_p>1.0 || !isfinite(p.top_p)))));
    $|  if(bad) { if(t==0) {results[2*r]=-1;results[2*r+1]=-3;} return; }
    $|  C* c=(C*)workspace+(uint64_t)r*N; const float* x=logits+(uint64_t)r*V;
    $|  __shared__ C best[256]; __shared__ int invalid[256];
    $|  C b={-INFINITY,INT_MAX}; int e=INT_MAX;
    $|  for(int i=t;i<V;i+=256) { C v={x[i],i}; if(!isfinite(v.value)) e=min(e,i); else if(before(v,b)) b=v; }
    $|  best[t]=b;invalid[t]=e;__syncthreads();
    $|  for(int s=128;s>0;s>>=1) {if(t<s) {if(before(best[t+s],best[t])) best[t]=best[t+s];invalid[t]=min(invalid[t],invalid[t+s]);}__syncthreads();}
    $|  if(invalid[0]!=INT_MAX) { if(t==0) {results[2*r]=-1;results[2*r+1]=invalid[0];} return; }
    $|  if(p.mode==0) { if(t==0) {results[2*r]=best[0].token;results[2*r+1]=-1;} return; }
    $|  // Fast 1-kernel shared-memory top-p/top-k path for concentrated distributions.
    $|  constexpr int FAST_MAX=1024;
    $|  __shared__ C sc[FAST_MAX];
    $|  __shared__ double sw[FAST_MAX];
    $|  __shared__ double tail_s[256];
    $|  __shared__ int mcount, fast_ok;
    $|  if(t==0) { mcount=0; fast_ok=0; }
    $|  __syncthreads();
    $|  const double max_d=(double)best[0].value;
    $|  const double cutoff=max_d-14.0*p.temperature;
    $|  double ltail=0.0;
    $|  for(int i=t;i<V;i+=256) {
    $|    float val=x[i];
    $|    if((double)val>=cutoff) {
    $|      int slot=atomicAdd(&mcount,1);
    $|      if(slot<FAST_MAX) { sc[slot].value=val; sc[slot].token=i; }
    $|    } else {
    $|      ltail+=exp(((double)val-max_d)/p.temperature);
    $|    }
    $|  }
    $|  tail_s[t]=ltail;
    $|  __syncthreads();
    $|  for(int s=128;s>0;s>>=1) { if(t<s) tail_s[t]+=tail_s[t+s]; __syncthreads(); }
    $|  const int m=mcount;
    $|  const double tail_sum=tail_s[0];
    $|  const bool eligible=(m>0 && m<=FAST_MAX) && (!(p.flags&1) || p.top_k<=m) && ((p.flags&2) || tail_sum==0.0);
    $|  if(eligible) {
    $|    int p2=2; while(p2<m) p2<<=1;
    $|    for(int i=m+t;i<p2;i+=256) { sc[i].value=-INFINITY; sc[i].token=INT_MAX; }
    $|    __syncthreads();
    $|    for(int width=2;width<=p2;width<<=1) {
    $|      for(int dist=width>>1;dist>0;dist>>=1) {
    $|        for(int i=t;i<p2;i+=256) {
    $|          int j=i^dist;
    $|          if(j>i) {
    $|            C a=sc[i],bv=sc[j];
    $|            if(before(a,bv)!=((i&width)==0)) { sc[i]=bv; sc[j]=a; }
    $|          }
    $|        }
    $|        __syncthreads();
    $|      }
    $|    }
    $|    const int ke=(p.flags&1)?min(p.top_k,m):m;
    $|    for(int i=t;i<ke;i+=256) sw[i]=exp(((double)sc[i].value-max_d)/p.temperature);
    $|    __syncthreads();
    $|    if(t==0) {
    $|      double kept=0.0;
    $|      for(int i=0;i<ke;++i) { kept=__dadd_rn(kept,sw[i]); sw[i]=kept; }
    $|      double total=(p.flags&1)?kept:__dadd_rn(kept,tail_sum);
    $|      if(kept>0.0 && isfinite(total) && (!(p.flags&2) || kept>p.top_p*total+1e-9*total)) {
    $|        int retained=ke; double mass=kept;
    $|        if(p.flags&2) {
    $|          double thresh=p.top_p*total;
    $|          int lo=0,hi=ke-1;
    $|          while(lo<hi) { int mid=lo+(hi-lo)/2; if(sw[mid]<thresh) lo=mid+1; else hi=mid; }
    $|          retained=lo+1; mass=sw[lo];
    $|        }
    $|        double unit=(double)(counter(p.seed,p.sample_index)>>11)*1.1102230246251565e-16;
    $|        double target=unit*mass;
    $|        int chosen=retained-1;
    $|        if(target<mass) {
    $|          int lo=0,hi=retained-1;
    $|          while(lo<hi) { int mid=lo+(hi-lo)/2; if(sw[mid]<=target) lo=mid+1; else hi=mid; }
    $|          chosen=lo;
    $|        }
    $|        results[2*r]=sc[chosen].token; results[2*r+1]=-1; fast_ok=1;
    $|      }
    $|    }
    $|    __syncthreads();
    $|    if(fast_ok) return;
    $|  }
    $|  // Exact fallback: materialize full candidate array and signal host to run full bitonic sort.
    $|  for(int i=t;i<N;i+=256) { C v={-INFINITY,INT_MAX}; if(i<V) {v.value=x[i];v.token=i;} c[i]=v; }
    $|  if(t==0) { results[2*r]=-1; results[2*r+1]=-2; }
    $|}
    $|extern "C" __global__ void luna_full_sampling_sort(const int* control,void* workspace,const int* stage,const int* results) {
    $|  int r=blockIdx.y; if(r>=control[0] || r>=R || parameters(control)[r].mode==0 || results[2*r+1]!=-2) return;
    $|  int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=N) return;
    $|  C* c=(C*)workspace+(uint64_t)r*N;
    $|  #if N >= 32
    $|  if(stage[1]<32) {
    $|    int width=stage[0];
    $|    if(stage[1]!=min(width/2,16)) return;
    $|    C a=c[i];
    $|    for(int d=stage[1]; d; d>>=1) {
    $|      C b={__shfl_xor_sync(0xffffffffu,a.value,d),__shfl_xor_sync(0xffffffffu,a.token,d)};
    $|      bool want_first=((i&width)==0)==((i&d)==0);
    $|      if(want_first?before(b,a):before(a,b)) a=b;
    $|    }
    $|    c[i]=a; return;
    $|  }
    $|  #endif
    $|  int j=i^stage[1]; if(j<=i) return;
    $|  C a=c[i],b=c[j];
    $|  if(before(a,b)!=((i&stage[0])==0)) {c[i]=b;c[j]=a;}
    $|}
    $|extern "C" __global__ void luna_full_sampling_weights(const int* control,void* workspace,const int* results) {
    $|  int r=blockIdx.y; if(r>=control[0] || r>=R || parameters(control)[r].mode==0 || results[2*r+1]!=-2) return;
    $|  P p=parameters(control)[r]; int k=(p.flags&1)?min(p.top_k,V):V; int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=k)return;
    $|  C* c=(C*)workspace+(uint64_t)r*N; double* w=(double*)((char*)workspace+\{offset}ULL)+(uint64_t)r*V;
    $|  w[i]=exp(((double)c[i].value-(double)c[0].value)/p.temperature);
    $|}
    $|extern "C" __global__ void luna_full_sampling_finish(const int* control,void* workspace,int* results) {
    $|  int r=blockIdx.x;if(r>=control[0] || r>=R || parameters(control)[r].mode==0 || results[2*r+1]!=-2)return;
    $|  P p=parameters(control)[r]; int k=(p.flags&1)?min(p.top_k,V):V;
    $|  C* c=(C*)workspace+(uint64_t)r*N;double* w=(double*)((char*)workspace+\{offset}ULL)+(uint64_t)r*V;
  prefix + "\n" + finish_source(program) + "\n}\n"
}
