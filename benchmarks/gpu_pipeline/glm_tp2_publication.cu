// Offline experiment ONLY for the 4096-wide TP2 FP32-before-round GLM
// plan, 32 prompt rows, local-combined-f32, <=3 verification rows. This
// is NOT a general all-reduce: it requires an immediate BF16 consumer.
// Build the nccl stub with LF_TP2_PUBLICATION_PROBE for this experiment.
// No interposition on NCCL or global process state.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdio>
#include <new>
#include <chrono>
#include <thread>

struct Id { char data[128]; };
using Stream = cudaStream_t;
using B = __nv_bfloat16;
extern "C" {
int ncclGetVersion(int*);
int ncclGetUniqueId(Id*);
int ncclCommInitRankConfig(void**,int,Id,int,void*);
int ncclCommGetAsyncError(void*,int*);
int ncclCommDestroy(void*);
int ncclCommAbort(void*);
int ncclAllReduce(const void*,void*,size_t,int,int,void*,Stream);
int ncclReduceScatter(const void*,void*,size_t,int,int,void*,Stream);
int ncclAllGather(const void*,void*,size_t,int,void*,Stream);
}

static constexpr int cols=4096, cap=32, fp32=7, bf16=9, sum=0, pending=7;
__global__ void lf_owned_round(const float* in,B* out,int n){
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i<n)out[i]=__float2bfloat16_rn(in[i]);
}
__global__ void lf_expand_publication(const B* in,float* out,int n){
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i<n)out[i]=__bfloat162float(in[i]);
}

struct Team {
  void *comm=nullptr;
  int rank=0;
  Stream compute=nullptr;
  B *scratch=nullptr;
  cudaEvent_t ready[2]{}, rounded[2]{}, gathered[2]{}, joined=nullptr;
  unsigned long sites=0;
  bool prepare(){
    if(cudaStreamCreateWithFlags(&compute,cudaStreamNonBlocking) ||
       cudaMalloc(&scratch,cap*cols*sizeof(B)) ||
       cudaEventCreateWithFlags(&joined,cudaEventDisableTiming))return false;
    for(int i=0;i<2;i++){
      if(cudaEventCreateWithFlags(&ready[i],cudaEventDisableTiming) ||
         cudaEventCreateWithFlags(&rounded[i],cudaEventDisableTiming) ||
         cudaEventCreateWithFlags(&gathered[i],cudaEventDisableTiming))return false;
    }
    return true;
  }
  ~Team(){
    if(compute)cudaStreamSynchronize(compute);
    for(int i=0;i<2;i++){
      if(ready[i])cudaEventDestroy(ready[i]);
      if(rounded[i])cudaEventDestroy(rounded[i]);
      if(gathered[i])cudaEventDestroy(gathered[i]);
    }
    if(joined)cudaEventDestroy(joined);
    if(scratch)cudaFree(scratch);
    if(compute)cudaStreamDestroy(compute);
  }
  // Wait for submission only. A CUDA event must not be inserted while
  // NCCL is still enqueuing a nonblocking operation on its user stream.
  int submit(int r){
    if(r!=pending)return r;
    auto until=std::chrono::steady_clock::now()+std::chrono::seconds(30);
    while(r==pending){
      int err=ncclCommGetAsyncError(comm,&r);
      if(err)return err;
      if(std::chrono::steady_clock::now()>=until)return 2;
      std::this_thread::yield();
    }
    return r;
  }
  int publish(const float* src,float* dst,int rows,Stream wire){
    // Disjoint even spans give each rank whole rows. Odd tail uses a
    // regular FP32 all-reduce. Only the original stream escapes this call.
    const int even=rows&~1;
    const int sizes[2]={2*(even/4)*cols,(even-2*(even/4))*cols};
    for(int i=0;i<2;i++){
      int at=i*sizes[0], half=sizes[i]/2, mine=at+rank*half;
      int err=submit(ncclReduceScatter(src+at,dst+mine,half,fp32,sum,comm,wire));
      if(err)return err;
      if(cudaEventRecord(ready[i],wire) || cudaStreamWaitEvent(compute,ready[i],0))return 1;
      lf_owned_round<<<half/256,256,0,compute>>>(dst+mine,scratch+mine,half);
      if(cudaPeekAtLastError() || cudaEventRecord(rounded[i],compute))return 1;
    }
    if(rows!=even){
      int err=submit(ncclAllReduce(src+even*cols,dst+even*cols,cols,fp32,sum,comm,wire));
      if(err)return err;
    }
    for(int i=0;i<2;i++){
      int at=i*sizes[0], half=sizes[i]/2;
      if(cudaStreamWaitEvent(wire,rounded[i],0))return 1;
      int err=submit(ncclAllGather(scratch+at+rank*half,scratch+at,half,bf16,comm,wire));
      if(err)return err;
      if(cudaEventRecord(gathered[i],wire) || cudaStreamWaitEvent(compute,gathered[i],0))return 1;
      lf_expand_publication<<<sizes[i]/256,256,0,compute>>>(scratch+at,dst+at,sizes[i]);
      if(cudaPeekAtLastError())return 1;
    }
    if(cudaEventRecord(joined,compute) || cudaStreamWaitEvent(wire,joined,0))return 1;
    if(++sites==1)fprintf(stderr,"TP2 publication active rank=%d rows=%d\n",rank,rows);
    return 0;
  }
};

extern "C" int lfProbe_ncclGetVersion(int* n){return ncclGetVersion(n);}
extern "C" int lfProbe_ncclGetUniqueId(Id* id){return ncclGetUniqueId(id);}
extern "C" int lfProbe_ncclCommInitRankConfig(Team** out,int world,Id id,int rank,void* config){
  *out=nullptr;
  if(world!=2 || rank<0 || rank>=2)return 4;
  Team* t=new(std::nothrow) Team;
  if(!t || !t->prepare()){delete t;return 1;}
  t->rank=rank;
  int r=ncclCommInitRankConfig(&t->comm,world,id,rank,config);
  if(!t->comm){delete t;return r?r:3;}
  *out=t;
  return r;
}
extern "C" int lfProbe_ncclCommGetAsyncError(Team* t,int* status){
  return ncclCommGetAsyncError(t->comm,status);
}
extern "C" int lfProbe_ncclCommDestroy(Team* t){
  int r=ncclCommDestroy(t->comm);delete t;return r;
}
extern "C" int lfProbe_ncclCommAbort(Team* t){
  int r=ncclCommAbort(t->comm);delete t;return r;
}
extern "C" int lfProbe_ncclAllGather(const void* in,void* out,size_t n,int type,Team* t,Stream s){
  return ncclAllGather(in,out,n,type,t->comm,s);
}
extern "C" int lfProbe_ncclAllReduce(const void* in,void* out,size_t n,int type,int op,Team* t,Stream s){
  if(type!=fp32 || op!=sum || n%cols || !n || n>cols*cap)return 4;
  if(n<=3*cols)return ncclAllReduce(in,out,n,type,op,t->comm,s);
  return t->publish((const float*)in,(float*)out,n/cols,s);
}
