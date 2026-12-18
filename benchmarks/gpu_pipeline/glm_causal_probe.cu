// nvcc -O3 -std=c++17 -arch=sm_121a glm_causal_probe.cu -lcuda -o causal
// causal OLD-RANK NEW-RANK OLD-HEAD NEW-HEAD rows [check]
// Run before loading the model. The quantizer test deliberately poisons
// only the future. The vocabulary test uses exactly representable rows;
// equivalence of real quantized proposals must be assessed by the target.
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
  CHECK(argc==6||argc==7);
  int rows=atoi(argv[5]);
  CHECK(rows>=1&&rows<=3);
  OK(cudaSetDevice(0));
  OK(cudaFree(nullptr));
  CUmodule mod[4];
  for(int a=0;a<4;a++)OK(cuModuleLoad(mod+a,argv[a+1]));
  auto c=buf<int>(4);
  c[0]=0;c[1]=1;c[2]=1;c[3]=rows;
  auto err=buf<int>(1);*err=0;
  for(int stage=0;stage<2;stage++){
    int n=stage?8192:4096;
    auto x=buf<B>(32*n);
    for(int r=0;r<32;r++)for(int j=0;j<n;j++)
      x[r*n+j]=B(float(j%57-28)*(r+1)*(r+1)/32.f);
    auto ref=buf<unsigned char>(32*n*9/16+128);
    auto out=buf<unsigned char>(32*n*9/16+128);
    auto scale=[=](unsigned char *p){return (float*)(p+32*n*9/16);};
    for(int a=0;a<2;a++){
      char name[100];
      snprintf(name,sizeof(name),"glm_routed_3_%squantize_%d_global",a?"token_":"",stage);
      auto g=sym(mod[a],name);
      snprintf(name,sizeof(name),"glm_routed_3_%squantize_%d_pack",a?"token_":"",stage);
      auto p=sym(mod[a],name);
      auto quant=[&](int live,B *in,unsigned char *dst){
        c[3]=live;
        run(g,a?32:1,256,c,in,dst,err);
        run(p,32*n/128,128,c,in,dst,err);
        OK(cudaDeviceSynchronize());
        CHECK(!*err);
      };
      quant(rows,x,out);
      for(int r=0;r<(a?rows:1);r++){
        // Always compare against legacy one-token quantization.
        c[3]=1;
        snprintf(name,sizeof(name),"glm_routed_3_quantize_%d_global",stage);
        run(sym(mod[0],name),1,256,c,x+r*n,ref,err);
        snprintf(name,sizeof(name),"glm_routed_3_quantize_%d_pack",stage);
        run(sym(mod[0],name),32*n/128,128,c,x+r*n,ref,err);
        OK(cudaDeviceSynchronize());
        bool same=scale(ref)[0]==scale(out)[r] &&
          !memcmp(ref,out+r*n/2,n/2) &&
          !memcmp(ref+32*n/2,out+32*n/2+r*n/16,n/16);
        if(!r)fprintf(stderr,"quant=%d token_scale=%d serial=%g row0=%g identical=%d\n",
                      stage,a,scale(ref)[0],scale(out)[r],same);
        CHECK(!*err && same==(a||rows==1));
      }
    }
  }
  c[3]=rows;
  constexpr int words=77440;
  auto ids=buf<int>(3);
  auto count=buf<int>(1);*count=rows;
  auto local=buf<float>(words*6);
  auto joined=buf<float>(words*6);
  auto wire=buf<unsigned>(words*3);
  for(int i=0;i<3;i++)ids[i]=i;
  for(int i=0;i<words*6;i++) local[i]=float(B((i%1023-511)*.015625f));
  auto pack=sym(mod[1],"glm_text_io_logits16_pack");
  auto join=sym(mod[1],"glm_text_io_logits16_join");
  for(int pass=0;pass<2;pass++){
    ids[0]=pass?-1:0;
    for(int a=0;a<2;a++)run(pack,3,256,c,count,ids,local+a*words*3,wire+a*words*3/2);
    run(join,3,256,count,wire,joined);
    OK(cudaDeviceSynchronize());
    for(int a=0;a<2;a++)for(int r=0;r<rows;r++)for(int i=0;i<words;i++){
      float v=joined[(2*r+a)*words+i];
      CHECK((pass&&!r)?std::isnan(v):v==local[(a*3+r)*words+i]);
    }
  }
  // Use the real full table sizes, both shards and both 8-bit boundaries.
  auto lo=buf<B>(words*4096);
  auto hi=buf<B>(words*4096);
  auto x=buf<B>(4096);
  auto w=buf<signed char>(words*2*4096);
  auto scales=buf<float>(words*2);
  auto baseline=buf<float>(words*2),candidate=buf<float>(words*2);
  for(int i=0;i<4096;i++)x[i]=B(float(i%11-5));
  for(int i=0;i<words*4096;i++){
    lo[i]=B(float(i%255-127));
    hi[i]=B(float(127-i%255)*.5f);
  }
  run(sym(mod[3],"lf_pack_vocab8"),words*2,256,lo,hi,w,scales);
  OK(cudaDeviceSynchronize());
  auto f0=sym(mod[2],"lf_vocab"),f1=sym(mod[3],"lf_vocab8");
  auto step=[&](int a){
    if(a)run(f1,19360,256,x,w,scales,candidate,c);
    else run(f0,19360,256,x,lo,hi,baseline,c);
  };
  step(0);step(1);OK(cudaDeviceSynchronize());
  CHECK(!memcmp(baseline,candidate,words*2*sizeof(float)));
  if(argc==6){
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
