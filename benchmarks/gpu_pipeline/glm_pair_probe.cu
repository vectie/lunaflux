// Run against the exported TP2 retain_first rank cubin, not a reimplementation.
// nvcc -O3 -arch=sm_121a glm_pair_probe.cu -lcuda -o probe && ./probe rank0.cubin
// Append triple for a three-row module. Resolve reference kernels in the same ABI.
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
using B = __nv_bfloat16;
#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr,"line %d: %s\n",__LINE__,#expr);std::exit(2); } } while(0)
#define OK(expr) CHECK((expr)==0)
template<class T> T* buffer(size_t n){
  T *p;
  OK(cudaMallocManaged(&p,n*sizeof(T)));
  for(size_t i=0;i<n;i++) p[i]=T((int(i%31)-14)*0.015625f);
  return p;
}
template<class... Args>
void launch(CUmodule mod,const char *name,int x,int y,Args... args){
  CUfunction kernel;
  OK(cuModuleGetFunction(&kernel,mod,name));
  void *params[]={&args...};
  OK(cuLaunchKernel(kernel,x,y,1,128,1,1,0,nullptr,params,nullptr));
  OK(cudaDeviceSynchronize());
}
int main(int argc,char **argv){
  CHECK(argc==2 || argc==3);
  const bool triple=argc==3;
  const int n=triple?3:2;
  OK(cudaSetDevice(0));
  OK(cudaFree(nullptr));
  CUmodule mod;
  OK(cuModuleLoad(&mod,argv[1]));
  constexpr int width=4096,state=width*128,history=width*3;
  int *ctl=buffer<int>(8);
  // Counts, offsets, slot and reset. Use nonzero initial states.
  ctl[2]=1;ctl[4]=ctl[6]=ctl[7]=0;
  B *x=buffer<B>(n*width), *w=buffer<B>(width*width);
  B *conv=buffer<B>(n*history), *refconv=buffer<B>(n*history);
  float *mem=buffer<float>(n*state), *refmem=buffer<float>(n*state);
  float *decay=buffer<float>(n*width), *out=buffer<float>(n*width), *ref=buffer<float>(n*width);
  B *y=buffer<B>(n*width), *z=buffer<B>(n*width), *refy=buffer<B>(n*width), *refz=buffer<B>(n*width);
  auto step=[&](int n,int row,B *past,float *cache,float *result,B *cy,B *dz){
    ctl[3]=ctl[5]=n;
    auto input=x+row*width;
    launch(mod,triple?"glm_triple_recurrent_0_15":"glm_pair_recurrent_0_15",1024,1,ctl,input,w,result+row*width);
    launch(mod,triple?"glm_triple_recurrent_0_conv":"glm_pair_recurrent_0_conv",32,1,ctl,ctl+4,ctl+6,ctl+7,input,w,past,cy+row*width);
    launch(mod,triple?"glm_triple_recurrent_0_delta":"glm_pair_recurrent_0_delta",1,32,ctl,ctl+4,ctl+6,ctl+7,input,input,input,
           decay+row*width,x+row*32,cache,dz+row*width);
  };
  step(n,0,conv,mem,out,y,z);
  step(1,0,refconv,refmem,ref,refy,refz);
  CHECK(!std::memcmp(conv+history,refconv,history*sizeof(B)));
  CHECK(!std::memcmp(mem+state,refmem,state*sizeof(float)));
  step(1,1,refconv,refmem,ref,refy,refz);
  if(n==3){
    CHECK(!std::memcmp(conv+2*history,refconv,history*sizeof(B)));
    CHECK(!std::memcmp(mem+2*state,refmem,state*sizeof(float)));
    step(1,2,refconv,refmem,ref,refy,refz);
  }
  CHECK(!std::memcmp(conv,refconv,history*sizeof(B)));
  CHECK(!std::memcmp(mem,refmem,state*sizeof(float)));
  CHECK(!std::memcmp(out,ref,n*width*sizeof(float)));
  CHECK(!std::memcmp(y,refy,n*width*sizeof(B)));
  CHECK(!std::memcmp(z,refz,n*width*sizeof(B)));
  // The shared expert's BF16 bank is [gate, up, down], each 4096*1024.
  // Reuse the projection weights. Neither row has a route multiplier.
  int *ids=buffer<int>(n), *map=buffer<int>(1);
  for(int i=0;i<n;i++)ids[i]=map[0]=0;
  auto expert=[&](int n,int row,B *act,float *weighted){
    ctl[3]=n;
    launch(mod,"glm_shared_4_gate_up",512,1,ctl,x+row*width,ids,map,w,act+row*1024);
    launch(mod,"glm_shared_4_down",2048,1,ctl,act+row*1024,ids,decay,map,w,weighted+row*width);
  };
  expert(n,0,y,out);
  expert(1,0,refy,ref);
  expert(1,1,refy,ref);
  if(n==3)expert(1,2,refy,ref);
  CHECK(!std::memcmp(y,refy,n*1024*sizeof(B)));
  CHECK(!std::memcmp(out,ref,n*width*sizeof(float)));
  if(n==3){
    // Layer 4 uses 32*8 jobs and 1024 BF16 intermediates per job.
    // Exercise both warp grouping and the >16 identical jobs fallback.
    constexpr int jobs=32*8, offset=jobs*1024*sizeof(B)/sizeof(int);
    int *routes=buffer<int>(jobs), *scratch=buffer<int>(offset+1+jobs*17);
    for(int rows=1;rows<=5;rows++){
      for(int pattern=0;pattern<3;pattern++){
        for(int j=0;j<rows*8;j++)
          routes[j]=pattern==0?(j+j/8*3)%11:pattern==1?j:7;
        ctl[3]=rows;
        launch(mod,"glm_routed_4_group",1,1,ctl,routes,scratch);
        int *meta=scratch+offset,groups=0;
        for(int i=0;i<rows*8;i++){
          bool seen=false;
          for(int j=0;j<i;j++)seen|=routes[i]==routes[j];
          if(seen)continue;
          int rank=0;
          for(int j=i;j<rows*8;j++)if(routes[i]==routes[j]){
            CHECK(meta[1+groups+rank/16]==routes[j]);
            CHECK(meta[1+jobs+groups*16+rank]==j);
            rank++;
          }
          for(int j=rank;j%16;j++)CHECK(meta[1+jobs+groups*16+j]==-1);
          groups+=(rank+15)/16;
        }
        CHECK(meta[0]==groups);
      }
    }
    OK(cudaFree(scratch));OK(cudaFree(routes));
  }
  OK(cudaFree(ids));
  OK(cudaFree(map));
  OK(cuModuleUnload(mod));
  void *owned[]={ctl,x,w,conv,refconv,mem,refmem,decay,out,ref,y,z,refy,refz};
  for(auto p:owned)OK(cudaFree(p));
  OK(cudaDeviceReset());
  puts("TP2 projection, convolution, delta first/final states, shared expert bitwise PASS");
}
