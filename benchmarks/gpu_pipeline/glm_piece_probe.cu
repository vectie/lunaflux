// TP2 replay with real GLM rank kernels and deterministic synthetic operands.
// nvcc -O3 -arch=sm_121a -std=c++17 glm_piece_probe.cu -lcuda -L... -l:libnccl.so.2
// Run once on each rank with the same NCCL_COMM_ID: probe rank old.cubin new.cubin
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <vector>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
using B=__nv_bfloat16;
using S=cudaStream_t;
using Event=cudaEvent_t;
struct Id {char bytes[128];};
extern "C" {
int ncclGetUniqueId(Id*);
int ncclCommInitRank(void**,int,Id,int);
int ncclCommDestroy(void*);
int ncclAllReduce(const void*,void*,size_t,int,int,void*,S);
}
#define CHECK(x) do{if(!(x)){fprintf(stderr,"failed line %d: %s\n",__LINE__,#x);exit(2);}}while(0)
#define OK(x) CHECK((x)==0)
struct Storage {
  std::vector<void*> buffers;
  template<class T>T* make(size_t n,int seed=0){
    T* p;
    OK(cudaMalloc(&p,n*sizeof(T)));
    buffers.push_back(p);
    if(seed){
      std::vector<T> a(n);
      unsigned x=seed;
      for(auto& v:a){x=1664525u*x+1013904223u;v=T(float(int(x>>16)-32768)/1048576.f);}
      OK(cudaMemcpy(p,a.data(),n*sizeof(T),cudaMemcpyHostToDevice));
    }else OK(cudaMemset(p,0,n*sizeof(T)));
    return p;
  }
  void release(){for(auto p:buffers)OK(cudaFree(p));}
};
CUfunction get(CUmodule m,const char *name){
  CUfunction f;
  OK(cuModuleGetFunction(&f,m,name));
  return f;
}
template<class... A> void launch(CUfunction f,S s,int blocks,int threads,A... args){
  void* p[]={&args...};
  OK(cuLaunchKernel(f,blocks,1,1,threads,1,1,0,s,p,nullptr));
}
int main(int argc,char** argv){
  const bool inputs_only=argc==5 && !strcmp(argv[4],"inputs-only");
  CHECK(inputs_only || (argc==4 && getenv("NCCL_COMM_ID")));
  int rank=atoi(argv[1]);
  CHECK(rank==0 || rank==1);
  OK(cudaSetDevice(0)); OK(cudaFree(nullptr));
  Id id{};
  if(!inputs_only)OK(ncclGetUniqueId(&id));
  void* comm=nullptr;
  if(!inputs_only)OK(ncclCommInitRank(&comm,2,id,rank));
  CUmodule mod[2];
  for(int i=0;i<2;i++)OK(cuModuleLoad(&mod[i],argv[i+2]));
  S calc,wire;
  OK(cudaStreamCreateWithFlags(&calc,cudaStreamNonBlocking));
  OK(cudaStreamCreateWithFlags(&wire,cudaStreamNonBlocking));
  Event begin,end,ready,committed;
  for(auto e:{&begin,&end,&ready,&committed})OK(cudaEventCreate(e));
  Storage mem;
  constexpr int D=4096,capacity=32,D32=D*capacity;
  auto x=mem.make<B>(D32,17+rank);
  auto w=mem.make<B>(D*D,113+rank);
  auto bank=mem.make<B>(3*D*1024,121+rank);
  auto ids=mem.make<int>(capacity),map=mem.make<int>(1);
  auto act=mem.make<B>(capacity*1024+2*545);
  auto shared=mem.make<float>(D32);
  auto routed=mem.make<float>(8*D32,13+rank);
  auto mix=mem.make<float>(capacity*8,72);
  auto routes=mem.make<int>(capacity*8);
  int picks[capacity*8];
  for(int i=0;i<capacity*8;i++)picks[i]=(i*17)%288;
  OK(cudaMemcpy(routes,picks,sizeof(picks),cudaMemcpyHostToDevice));
  auto count=mem.make<int>(33*4);
  for(int n=1;n<=32;n++)OK(cudaMemcpy(count+n*4+3,&n,4,cudaMemcpyHostToDevice));
  auto group=get(mod[1],"glm_shared_3_group"),gate=get(mod[1],"glm_shared_3_gate_up");
  auto down=get(mod[1],"glm_shared_3_down"),combine=get(mod[1],"glm_moe_combine_3_local_f32");
  auto proj=get(mod[1],"glm_triple_recurrent_0_15");
  auto out=mem.make<float>(D32),base=mem.make<float>(D32);
  auto check=[&](int rows){
    std::vector<float> a(rows*D),b(rows*D);
    OK(cudaMemcpy(a.data(),base,a.size()*4,cudaMemcpyDeviceToHost));
    OK(cudaMemcpy(b.data(),out,b.size()*4,cudaMemcpyDeviceToHost));
    bool nonzero=false;
    for(size_t i=0;i<a.size();i++){CHECK(std::isfinite(a[i]));nonzero|=a[i]!=0.f;}
    CHECK(nonzero && !memcmp(a.data(),b.data(),a.size()*4));
  };
  CUfunction input[2];
  B* table[6];B* y[2];
  int width[]={4096,4096,4096,128,32,128};
  for(int i=0;i<6;i++)table[i]=mem.make<B>(width[i]*D,83+i+rank);
  for(int i=0;i<2;i++){
    input[i]=get(mod[i],"glm_triple_recurrent_0_inputs");
    y[i]=mem.make<B>(6*D32);
  }
  OK(cudaDeviceSynchronize());
  auto duration=[&](){
    OK(cudaEventRecord(end,calc));OK(cudaEventSynchronize(end));
    float ms;OK(cudaEventElapsedTime(&ms,begin,end));return ms*1000.f;
  };
  for(int rows:{1,2,3,17,32}){
    auto run=[&](int k){
      B* a=y[k];
      launch(input[k],calc,3144,128,count+4*rows,x,table[0],a,table[1],a+D32,
        table[2],a+2*D32,table[3],a+3*D32,table[4],a+4*D32,table[5],a+5*D32);
    };
    run(0);run(1);OK(cudaStreamSynchronize(calc));
    for(int i=0;i<6;i++){
      std::vector<B> a(rows*width[i]),b(a.size());
      OK(cudaMemcpy(a.data(),y[0]+i*D32,a.size()*2,cudaMemcpyDeviceToHost));
      OK(cudaMemcpy(b.data(),y[1]+i*D32,b.size()*2,cudaMemcpyDeviceToHost));
      CHECK(!memcmp(a.data(),b.data(),a.size()*2));
    }
    for(int t=0;t<5;t++){
      float times[2];
      for(int i=0;i<2;i++){
        int a=(t+i)%2;
        OK(cudaEventRecord(begin,calc));
        for(int j=0;j<8;j++)run(a);
        times[a]=duration()/8;
      }
      printf("inputs %d %d %.3f %.3f\n",rows,t,times[0],times[1]);
    }
  }
  if(!inputs_only)for(int branch:{0,1})for(int rows:{17,30,32}){
    // Keep both pieces inside the same WMMA lowering, even on odd tails.
    int cut=rows>=20?16:rows/2;
    auto fill=[&](int at,int n,float* dst){
      int* c=count+4*n;
      if(!branch){launch(proj,calc,1024,128,c,x+D*at,w,dst+D*at);return;}
      launch(group,calc,1,128,c,ids,act);
      launch(gate,calc,512,128,c,x+D*at,ids,map,bank,act);
      launch(down,calc,2048,128,c,act,ids,mix,map,bank,shared);
      launch(combine,calc,512,256,c,routes+8*at,mix+8*at,routed+8*D*at,shared,dst+D*at);
    };
    auto reduce=[&](float* dst,int n,S s){
      OK(ncclAllReduce(dst,dst,n*D,7,0,comm,s));
    };
    auto run=[&](int mode){
      if(!mode){fill(0,rows,base);reduce(base,rows,calc);return;}
      fill(0,cut,out);
      if(mode==2){
        OK(cudaEventRecord(ready,calc));OK(cudaStreamWaitEvent(wire,ready,0));
        reduce(out,cut,wire);OK(cudaEventRecord(committed,wire));
      }else reduce(out,cut,calc);
      fill(cut,rows-cut,out);
      if(mode==2)OK(cudaStreamWaitEvent(calc,committed,0));
      reduce(out+cut*D,rows-cut,calc);
    };
    run(0);
    for(int m:{1,2}){
      run(m);OK(cudaStreamSynchronize(calc));check(rows);
    }
    for(int t=0;t<6;t++){
      float times[3];
      for(int i=0;i<3;i++){
        int m=(t+(t<3?i:2-i))%3;
        OK(cudaEventRecord(begin,calc));
        for(int j=0;j<8;j++)run(m);
        times[m]=duration()/8;
      }
      printf("%s %d %d %.3f %.3f %.3f\n",branch?"shared":"output",rows,t,times[0],times[1],times[2]);
    }
  }
  for(auto e:{begin,end,ready,committed})OK(cudaEventDestroy(e));
  OK(cudaStreamDestroy(wire));OK(cudaStreamDestroy(calc));
  if(comm)OK(ncclCommDestroy(comm));
  mem.release();
  for(auto m:mod)OK(cuModuleUnload(m));
  OK(cudaDeviceReset());
}
