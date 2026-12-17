// Run against the exported TP2 retain_first rank cubin, not a reimplementation.
// nvcc -O3 -arch=sm_121a glm_pair_probe.cu -lcuda -o probe && ./probe rank0.cubin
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
  CHECK(argc==2);
  OK(cudaSetDevice(0));
  OK(cudaFree(nullptr));
  CUmodule mod;
  OK(cuModuleLoad(&mod,argv[1]));
  constexpr int width=4096,state=width*128,history=width*3;
  int *ctl=buffer<int>(8);
  // Counts, offsets, slot and reset. Use nonzero initial states.
  ctl[2]=1;ctl[4]=ctl[6]=ctl[7]=0;
  B *x=buffer<B>(2*width), *w=buffer<B>(width*width);
  B *conv=buffer<B>(2*history), *refconv=buffer<B>(2*history);
  float *mem=buffer<float>(2*state), *refmem=buffer<float>(2*state);
  float *decay=buffer<float>(2*width), *out=buffer<float>(2*width), *ref=buffer<float>(2*width);
  B *y=buffer<B>(2*width), *z=buffer<B>(2*width), *refy=buffer<B>(2*width), *refz=buffer<B>(2*width);
  auto step=[&](int n,int row,B *past,float *cache,float *result,B *cy,B *dz){
    ctl[3]=ctl[5]=n;
    auto input=x+row*width;
    launch(mod,"glm_pair_recurrent_0_15",1024,1,ctl,input,w,result+row*width);
    launch(mod,"glm_pair_recurrent_0_conv",32,1,ctl,ctl+4,ctl+6,ctl+7,input,w,past,cy+row*width);
    launch(mod,"glm_pair_recurrent_0_delta",1,32,ctl,ctl+4,ctl+6,ctl+7,input,input,input,
           decay+row*width,x+row*32,cache,dz+row*width);
  };
  step(2,0,conv,mem,out,y,z);
  step(1,0,refconv,refmem,ref,refy,refz);
  CHECK(!std::memcmp(conv+history,refconv,history*sizeof(B)));
  CHECK(!std::memcmp(mem+state,refmem,state*sizeof(float)));
  step(1,1,refconv,refmem,ref,refy,refz);
  CHECK(!std::memcmp(conv,refconv,history*sizeof(B)));
  CHECK(!std::memcmp(mem,refmem,state*sizeof(float)));
  CHECK(!std::memcmp(out,ref,2*width*sizeof(float)));
  CHECK(!std::memcmp(y,refy,2*width*sizeof(B)));
  CHECK(!std::memcmp(z,refz,2*width*sizeof(B)));
  // The shared expert's BF16 bank is [gate, up, down], each 4096*1024.
  // Reuse the projection weights. Neither row has a route multiplier.
  int *ids=buffer<int>(2), *map=buffer<int>(1);
  ids[0]=ids[1]=map[0]=0;
  auto expert=[&](int n,int row,B *act,float *weighted){
    ctl[3]=n;
    launch(mod,"glm_shared_4_gate_up",512,1,ctl,x+row*width,ids,map,w,act+row*1024);
    launch(mod,"glm_shared_4_down",2048,1,ctl,act+row*1024,ids,decay,map,w,weighted+row*width);
  };
  expert(2,0,y,out);
  expert(1,0,refy,ref);
  expert(1,1,refy,ref);
  CHECK(!std::memcmp(y,refy,2*1024*sizeof(B)));
  CHECK(!std::memcmp(out,ref,2*width*sizeof(float)));
  OK(cudaFree(ids));
  OK(cudaFree(map));
  OK(cuModuleUnload(mod));
  void *owned[]={ctl,x,w,conv,refconv,mem,refmem,decay,out,ref,y,z,refy,refz};
  for(auto p:owned)OK(cudaFree(p));
  OK(cudaDeviceReset());
  puts("TP2 projection, convolution, delta first/final states, shared expert bitwise PASS");
}
