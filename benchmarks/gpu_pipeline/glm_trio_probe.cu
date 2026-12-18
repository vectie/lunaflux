// nvcc -O3 -std=c++17 -arch=sm_121a glm_trio_probe.cu -lcuda -o proof
// proof rank.cubin previous-head.cubin sharded-head.cubin rows [check]
// -DLF_COMPARE_Q4: compare two Q4 heads on identical inputs and tables.
// The timing comparison is local projection only. End-to-end tests include
// packet exchange and the reductions. Use Q4 and INT8 exact synthetic rows.
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#define CHECK(x) do { if(!(x)){fprintf(stderr,"failed %s:%d\n",#x,__LINE__);exit(2);} }while(0)
#define OK(x) CHECK((x)==0)
using B=__nv_bfloat16;
std::vector<void*> owned;
template<class T> T *buf(size_t n) {
  T *p;
  OK(cudaMallocManaged(&p,n*sizeof(T)));
  owned.push_back(p);
  return p;
}
CUfunction sym(CUmodule m,const char *name){
  CUfunction f;
  OK(cuModuleGetFunction(&f,m,name));
  return f;
}
template<typename... T> void run(CUfunction f,int grid,int threads,T... args){
  void *params[]={&args...};
  OK(cuLaunchKernel(f,grid,1,1,threads,1,1,0,nullptr,params,nullptr));
}
int main(int argc,char **argv){
  CHECK(argc==5||argc==6);
  int rows=atoi(argv[4]);
  CHECK(rows>=1&&rows<=3);
  OK(cudaSetDevice(0));
  OK(cudaFree(nullptr));
  CUmodule mod[3];
  for(int i=0;i<3;++i)OK(cuModuleLoad(mod+i,argv[i+1]));
  auto c=buf<int>(5);c[0]=0;c[1]=1;c[2]=1;c[3]=rows;
  // First routed layer. One expert bank, a distinct route for every job.
  // 0x22 encodes two ones and 0x38 is E4M3 one. Gate and Up each sum to 1.
  auto bank=buf<unsigned char>(7077936);
  for(int i=0;i<3;i++){
    auto w=bank+i*2359312;
    memset(w,0x22,2097152);
    memset(w+2097152,0x38,262144);
    *(float*)(w+2359296)=1.f;
  }
  auto input=buf<B>(32*4096),act=buf<B>(32*8*1024+9000);
  auto idx=buf<int>(256),map=buf<int>(288);
  auto mix=buf<float>(256),dots=buf<float>(256*4096);
  for(int j=0;j<32*4096;j++)input[j]=B(1.f/4096);
  for(int j=0;j<256;j++){idx[j]=j;map[j]=0;mix[j]=.125f;}
  run(sym(mod[0],"glm_routed_3_gate_up"),4096,128,c,input,idx,map,bank,act);
  run(sym(mod[0],"glm_routed_3_down"),16384,128,c,act,idx,mix,map,bank,dots);
  OK(cudaDeviceSynchronize());
  const float oracle=float(B(1.f/(1.f+expf(-1.f))));
  for(int j=0;j<rows*8*1024;j++)CHECK(float(act[j])==oracle);
  for(int j=0;j<rows*8*4096;j++)CHECK(dots[j]==1024.f*oracle);
  // First position, last prefix including tail, and first ranked window.
  // The last row has equal scores, so IDs 0..2047 must win in order.
  auto pos=buf<int>(3),seq=buf<int>(3),off=buf<int>(2);
  auto ids=buf<int>(129),gen=buf<int>(129),keys=buf<int>(2064);
  auto valid=buf<int>(516),out=buf<int>(32*2051);
  auto q=buf<B>(3*4096),weights=buf<B>(3*32),pool=buf<B>(516*66);
  auto scratch=buf<float>(3*131072);
  memset(q,0,3*8192);memset(weights,0,3*64);memset(pool,0,516*132);
  pos[0]=0;pos[1]=2050;pos[2]=2051;off[0]=0;off[1]=129;
  for(int i=0;i<3;i++)seq[i]=0;
  for(int i=0;i<129;i++){ids[i]=128-i;gen[i]=7;}
  for(int i=0;i<2064;i++)keys[i]=7;
  for(int i=0;i<516;i++)valid[i]=7;
  for(int i=0;i<3*131072;i++)scratch[i]=-17.f;
  valid[512]=6;
  for(int phase=0;phase<2;phase++){
    CUfunction fn;
    bool striped=false;
    if(phase)fn=sym(mod[0],"glm_sparse_3_attention_index");
    else {
      CUresult result=cuModuleGetFunction(&fn,mod[0],"glm_sparse_3_attention_index_scores_v2");
      striped=result==CUDA_SUCCESS;
      if(result==CUDA_ERROR_NOT_FOUND)fn=sym(mod[0],"glm_sparse_3_attention_index_scores");
      else OK(result);
    }
    run(fn,phase?32:(striped?2048:32*2048),128,c,pos,q,weights,pool,idx,valid,idx,keys,out,scratch,seq,off,ids,gen);
  }
  OK(cudaDeviceSynchronize());
  CHECK(out[0]==0&&out[1]==-1);
  if(rows>=2){
    CHECK(scratch[131072]==-17.f);
    for(int i=0;i<2051;i++)CHECK(out[2051+i]==(i<4?-1:i));
  }
  if(rows==3){
    CHECK(scratch[262145]==0.f);
    for(int i=0;i<2048;i++)CHECK(out[4102+i]==i+4);
    CHECK(out[4102+2048]==-1);
  }
  const int words=77440;
  auto lo=buf<B>(words*4096),x=buf<B>(4096);
#ifndef LF_COMPARE_Q4
  auto w=buf<signed char>(words*2*4096);
  auto scales=buf<float>(words*2);
#endif
  auto packed=buf<unsigned>(words*512),params=buf<unsigned>(words*64);
  auto baseline=buf<float>(words*2),candidate=buf<float>(words);
  auto best=buf<int>(256);auto pair=buf<unsigned>(2);
  for(int i=0;i<4096;i++)x[i]=B(float(i%11-5));
  for(int i=0;i<words*4096;i++)lo[i]=B(float((112+i%16)*((i/4096)%2?-1:1)));
#ifndef LF_COMPARE_Q4
  run(sym(mod[1],"lf_pack_vocab8"),words*2,256,lo,lo,w,scales);
#endif
  run(sym(mod[2],"lf_pack_vocab4"),words,256,lo,packed,params);
  OK(cudaDeviceSynchronize());
#ifdef LF_COMPARE_Q4
  auto f0=sym(mod[1],"lf_vocab4"),f1=sym(mod[2],"lf_vocab4");
#else
  auto f0=sym(mod[1],"lf_vocab8"),f1=sym(mod[2],"lf_vocab4");
#endif
  auto step=[&](int a){
    if(a)run(f1,9680,256,x,packed,params,candidate);
#ifdef LF_COMPARE_Q4
    else run(f0,9680,256,x,packed,params,baseline);
#else
    else run(f0,19360,256,x,w,scales,baseline,c);
#endif
  };
  step(0);step(1);
  run(sym(mod[2],"lf_shard_blocks"),256,256,candidate,best);
  run(sym(mod[2],"lf_shard_best"),1,256,candidate,best,pair);
  OK(cudaDeviceSynchronize());
  CHECK(!memcmp(baseline,candidate,words*sizeof(float)));
  CHECK(pair[1]==unsigned(baseline[0]<baseline[1]));
  if(argc==5){
    cudaEvent_t begin,end;
    OK(cudaEventCreate(&begin));OK(cudaEventCreate(&end));
    step(0);step(1);
    for(int t=0;t<5;t++){
      float us[2];
      for(int j=0;j<2;j++){
        int a=(t+j)%2;
        OK(cudaEventRecord(begin));
        for(int k=0;k<8;k++)step(a);
        OK(cudaEventRecord(end));OK(cudaEventSynchronize(end));
        OK(cudaEventElapsedTime(us+a,begin,end));
        us[a]*=125;
      }
      printf("tokens=%d rows=%d trial=%d old_us=%f new_us=%f bitwise=true maxabs=0 oracle_maxabs=0\n",rows,rows,t,us[0],us[1]);
    }
    OK(cudaEventDestroy(end));OK(cudaEventDestroy(begin));
  }
  for(auto p:owned)OK(cudaFree(p));
  for(auto m:mod)OK(cuModuleUnload(m));
  OK(cudaDeviceReset());
}
