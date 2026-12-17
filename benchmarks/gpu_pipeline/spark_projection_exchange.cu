// Offline only. Link the same NCCL library as the two participating owners.
// Arguments: rank, original rank cubin, private bootstrap pathname, output prefix.
// Rank 0 creates the bootstrap file. Transfer it privately to rank 1.
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

struct UniqueId { char data[128]; };
extern "C" {
int ncclGetUniqueId(UniqueId *);
int ncclCommInitRank(void **, int, UniqueId, int);
int ncclAllReduce(const void *, void *, size_t, int, int, void *, cudaStream_t);
int ncclCommDestroy(void *);
}
#define OK(call) do { int rc = (call); if (rc != 0) { \
  std::fprintf(stderr,"%s failed (%d) at line %d\n",#call,rc,__LINE__); \
  std::exit(2); } } while (0)
using B = __nv_bfloat16;
constexpr int H = 4096, N = 12576, Message = 9 * H;

struct Regions {
  B *weights[6];
  B *out[6];
};

// Even and odd lanes remain independent until the last distance=1 addition.
// Half-warp boundaries are masked explicitly. No fused multiply-add.
__global__ void paired(const int *counts, const B *x, Regions regions) {
  if (counts[3] != 1) return;
  int block = blockIdx.x;
  int r = block < 1536 ? block / 512 : block < 1552 ? 3 : block < 1556 ? 4 : 5;
  int base = r < 4 ? r*512 : r == 4 ? 1552 : 1556;
  int column = (block-base)*8 + threadIdx.x/16;
  int lane = threadIdx.x%16;
  const B *w = regions.weights[r] + column*H;
  float even=0, odd=0;
  for (int k=lane; k<H/2; k+=16) {
    auto a=__bfloat1622float2(reinterpret_cast<const __nv_bfloat162 *>(x)[k]);
    auto b=__bfloat1622float2(reinterpret_cast<const __nv_bfloat162 *>(w)[k]);
    even=__fadd_rn(even,__fmul_rn(a.x,b.x));
    odd=__fadd_rn(odd,__fmul_rn(a.y,b.y));
  }
  #pragma unroll
  for(int d=8; d>0; d/=2) {
    even=__fadd_rn(even,__shfl_down_sync(0xffffffffU,even,d,16));
    odd=__fadd_rn(odd,__shfl_down_sync(0xffffffffU,odd,d,16));
  }
  if(!lane) regions.out[r][column]=__float2bfloat16_rn(__fadd_rn(even,odd));
}

// Read one 16-byte vector per lane. .cg populates L2, bypassing L1.
__global__ void read_ahead(const uint4 *p, int vectors) {
  for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<vectors;i+=gridDim.x*blockDim.x) {
    uint4 value;
    asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
      : "=r"(value.x),"=r"(value.y),"=r"(value.z),"=r"(value.w)
      : "l"(p+i) : "memory");
  }
}

template<class T> T *upload(const std::vector<T> &data) {
  T *p;
  OK(cudaMalloc(&p, data.size()*sizeof(T)));
  OK(cudaMemcpy(p,data.data(),data.size()*sizeof(T),cudaMemcpyHostToDevice));
  return p;
}

int main(int argc,char **argv) {
  if(argc!=5 || (std::string(argv[1])!="0" && std::string(argv[1])!="1")) return 1;
  const int rank=std::atoi(argv[1]);
  OK(cudaSetDevice(0));
  OK(cudaFree(nullptr));
  CUmodule mod;
  CUfunction input;
  OK(cuModuleLoad(&mod,argv[2]));
  OK(cuModuleGetFunction(&input,mod,"glm_recurrent_0_inputs"));
  UniqueId id;
  if(!rank) {
    OK(ncclGetUniqueId(&id));
    FILE *f=std::fopen(argv[3],"wbx");
    if(!f || std::fwrite(&id,sizeof(id),1,f)!=1 || std::fclose(f)) return 3;
  } else {
    FILE *f=std::fopen(argv[3],"rb");
    if(!f || std::fread(&id,sizeof(id),1,f)!=1 || std::fclose(f)) return 3;
  }
  void *comm;
  OK(ncclCommInitRank(&comm,2,id,rank));
  cudaStream_t main,side;
  cudaEvent_t fork,join,start,finish;
  OK(cudaStreamCreateWithFlags(&main,cudaStreamNonBlocking));
  OK(cudaStreamCreateWithFlags(&side,cudaStreamNonBlocking));
  OK(cudaEventCreateWithFlags(&fork,cudaEventDisableTiming));
  OK(cudaEventCreateWithFlags(&join,cudaEventDisableTiming));
  OK(cudaEventCreate(&start));
  OK(cudaEventCreate(&finish));
  auto counts=upload<int>({0,0,0,1});
  auto send=upload(std::vector<float>(Message,float(rank+1)));
  auto recv=upload(std::vector<float>(Message,0));
  std::vector<B> host(N*H), x(H);
  unsigned rng=42+rank;
  auto draw=[&]() {
    rng=1664525u*rng+1013904223u;
    return __float2bfloat16_rn((int(rng>>8)-8388608)*0x1p-23f);
  };
  for(auto &v:host) v=draw();
  for(auto &v:x) v=draw();
  auto weights=upload(host), act=upload(x);
  auto y=upload(std::vector<B>(N));
  Regions region;
  void *args[14]={&counts,&act};
  int offset=0;
  for(int i=0;i<6;++i) {
    region.weights[i]=weights+offset*H;
    region.out[i]=y+offset;
    args[i*2+2]=&region.weights[i];
    args[i*2+3]=&region.out[i];
    offset+=i<3 ? H : i==4 ? 32 : 128;
  }
  // Independent strided, round-to-nearest host reference for every column.
  std::vector<B> oracle(N);
  for(int c=0;c<N;++c) {
    float lanes[32]={};
    for(int k=0;k<H;++k)
      lanes[k%32]+=float(x[k])*float(host[c*H+k]);
    for(int d=16;d;d/=2)
      for(int i=0;i<d;++i) lanes[i]+=lanes[i+d];
    oracle[c]=__float2bfloat16_rn(lanes[0]);
  }
  auto submit=[&](int variant) {
    if(variant>=2) {
      OK(cudaEventRecord(fork,main));
      OK(cudaStreamWaitEvent(side,fork));
      read_ahead<<<64,128,0,side>>>(reinterpret_cast<uint4 *>(weights),
                                   (1 << (variant-1))*65536);
      OK(cudaEventRecord(join,side));
    }
    OK(ncclAllReduce(send,recv,Message,7,0,comm,main));
    if(variant>=2) OK(cudaStreamWaitEvent(main,join));
    if(variant==1) paired<<<N/8,128,0,main>>>(counts,act,region);
    else OK(cuLaunchKernel(input,N/4,1,1,128,1,1,0,main,args,nullptr));
    OK(cudaGetLastError());
  };
  submit(0);
  OK(cudaStreamSynchronize(main));
  std::array<cudaGraphExec_t,5> graphs;
  // Amortize repeated CUDA graph submissions, as in the service windows.
  const int chain = std::getenv("EIGHT_SITES") ? 8 : 1;
  for(int v=0;v<5;++v) {
    cudaGraph_t graph;
    OK(cudaStreamBeginCapture(main,cudaStreamCaptureModeGlobal));
    for (int site=0;site<chain;++site) submit(v);
    OK(cudaStreamEndCapture(main,&graph));
    OK(cudaGraphInstantiate(&graphs[v],graph,0));
    OK(cudaGraphDestroy(graph));
    OK(cudaMemsetAsync(y,0xff,N*sizeof(B),main));
    OK(cudaMemsetAsync(recv,0xff,Message*sizeof(float),main));
    OK(cudaGraphLaunch(graphs[v],main));
    OK(cudaStreamSynchronize(main));
    std::vector<B> actual(N);
    std::vector<float> reduced(Message);
    OK(cudaMemcpy(actual.data(),y,N*sizeof(B),cudaMemcpyDeviceToHost));
    OK(cudaMemcpy(reduced.data(),recv,Message*sizeof(float),cudaMemcpyDeviceToHost));
    for(float result:reduced) if(result!=3.f) return 4;
    for(int j=0;j<N;++j) if(std::memcmp(&actual[j],&oracle[j],sizeof(B))) {
      std::fprintf(stderr,"variant %d differs at %d\n",v,j); return 5;
    }
  }
  std::puts("correctness=passed rank-local BF16 and NCCL F32");
  auto elapsed=[&](int variant) {
    for(int i=0;i<8;++i) OK(cudaGraphLaunch(graphs[variant],main));
    OK(cudaEventRecord(start,main));
    constexpr int runs=96;
    for(int i=0;i<runs/chain;++i) OK(cudaGraphLaunch(graphs[variant],main));
    OK(cudaEventRecord(finish,main));
    OK(cudaEventSynchronize(finish));
    float ms;
    OK(cudaEventElapsedTime(&ms,start,finish));
    return ms*1000/runs;
  };
  if(std::string(argv[4])!="check") for(int v=1;v<5;++v) {
    std::string name=std::string(argv[4])+std::to_string(v);
    FILE *f=std::fopen(name.c_str(),"wx");
    if(!f) return 6;
    for(int i=0;i<5;++i) {
      float first=elapsed(i%2?v:0);
      float last=elapsed(i%2?0:v);
      std::fprintf(f,"tokens=1 trial=%d old_us=%.4f new_us=%.4f maxabs=0 oracle_maxabs=0 bitwise=true\n",
                   i,i%2?last:first,i%2?first:last);
    }
    OK(std::fclose(f));
  }
  for(auto graph:graphs) OK(cudaGraphExecDestroy(graph));
  OK(cudaEventDestroy(fork));
  OK(cudaEventDestroy(join));
  OK(cudaEventDestroy(start));
  OK(cudaEventDestroy(finish));
  OK(cudaStreamDestroy(side));
  OK(cudaStreamDestroy(main));
  OK(ncclCommDestroy(comm));
  OK(cudaFree(counts));
  OK(cudaFree(act));
  OK(cudaFree(weights));
  OK(cudaFree(y));
  OK(cudaFree(recv));
  OK(cudaFree(send));
  OK(cuModuleUnload(mod));
  OK(cudaDeviceReset());
}
