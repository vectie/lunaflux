// Compare the 32-row TP2 artifact to a wider one. The service benchmark
// owns the real weights. Here, expert IDs address separate packed banks.
// nvcc -O2 -arch=sm_121a -std=c++17 -lineinfo glm_prompt_matched.cu -lcuda
#include "glm_matched_probe.cuh"
#include <cstring>

static CUmodule mod[2];
static int cap[2]={32,96};
static bool timing;
template<class T> static void same(T *a,T *b,int n,const char *label) {
  OK(cudaDeviceSynchronize());
  for(int i=0;i<n;i++)if(memcmp(a+i,b+i,sizeof(T))){
    fprintf(stderr,"%s differs at %d\n",label,i);exit(3);
  }
}
template<class Op> static void measure(const char *name,Op run,int repeat=10) {
  if(!timing)return;
  cudaEvent_t a,b;OK(cudaEventCreate(&a));OK(cudaEventCreate(&b));
  for(int i=-1;i<5;i++){
    float us[2];
    for(int t=0;t<2;t++){
      int j=t^(i&1);
      OK(cudaEventRecord(a));
      for(int r=0;r<repeat;r++)run(j);
      OK(cudaEventRecord(b));OK(cudaEventSynchronize(b));
      float ms;OK(cudaEventElapsedTime(&ms,a,b));us[j]=ms*1000/repeat;
    }
    if(i>=0)printf("%s %d %.4f %.4f us\n",name,i,us[0],us[1]);
  }
  OK(cudaEventDestroy(a));OK(cudaEventDestroy(b));
}
static B *values(int n) {
  B *x=alloc<B>(n);
  for(int i=0;i<n;i++)x[i]=float((i*73u%251)-125.f)/512.f;
  return x;
}
static void dense(int *c) {
  constexpr int h=4096;
  auto x=values(32*4*h),w=values(h*h);
  float *params=alloc<float>(24);
  for(int j=0;j<24;j++)params[j]=(j%7+1)*.125f;
  CUfunction k[2],tail[2];
  float *out[2],*scratch[2],*mix[2];
  B *y[2];
  for(int j=0;j<2;j++){
    k[j]=symbol(mod[j],"glm_triple_recurrent_8_15");
    tail[j]=symbol(mod[j],"glm_hyper_ffn_0_tail_function_tree_tiles_v1");
    out[j]=alloc<float>(32*h);y[j]=alloc<B>(32*h*2);
    scratch[j]=alloc<float>(25*cap[j]);mix[j]=alloc<float>(32*36);
    for(int i=0;i<cap[j];i++)scratch[j][i]=1.f;
    for(int i=0;i<cap[j]*24;i++)scratch[j][cap[j]+i]=(i%17-8)*.25f;
  }
  auto proj=[&](int j){call(k[j],1024,128,c,x,w,out[j]);};
  auto hc=[&](int j){
    call(tail[j],cap[j],256,c,x,scratch[j],params,params,mix[j],mix[j]+128,
      y[j],w,y[j]+32*h,mix[j]+640);
  };
  for(int rows:{1,2,3,15,16,17,32}){
    c[3]=rows;
    for(int j=0;j<2;j++){proj(j);hc(j);}
    same(out[0],out[1],rows*h,"KDA");
    same(y[0],y[1],rows*h,"collapse");
    same(y[0]+32*h,y[1]+32*h,rows*h,"RMS");
    same(mix[0],mix[1],rows*4,"post");
    same(mix[0]+128,mix[1]+128,rows*16,"initial");
    same(mix[0]+640,mix[1]+640,rows*16,"sinkhorn");
  }
  puts("KDA + HC bitwise equal");
  c[3]=3;measure("KDA3",proj);measure("HCtail3",hc);
}
static void routed(){
  constexpr int h=4096,n=1024,d=2359312,experts=73;
  auto src=alloc<unsigned char>(3*d),bank=alloc<unsigned char>(size_t(experts)*3*d);
  for(int j=0;j<3;j++){
    auto plane=src+j*d;
    for(int b=0;b<h*n/2;b++)plane[b]=b*73u+(b>>4);
    memset(plane+h*n/2,0x35,d-h*n/2);
    *(float*)(plane+d-16)=0.015625f;
  }
  call(symbol(mod[0],"glm_routed_3_prepare_bank"),256,256,src,bank);
  OK(cudaDeviceSynchronize());
  for(int e=1;e<experts;e++)
    OK(cudaMemcpy(bank+size_t(e)*3*d,bank,3*d,cudaMemcpyDeviceToDevice));
  auto x=values(cap[1]*h);
  int *ids=alloc<int>(cap[1]*8),*map=alloc<int>(288),*count=alloc<int>(4);
  for(int e=0;e<288;e++)map[e]=e<experts?e:-1;
  for(int i=0;i<cap[1]*8;i++)ids[i]=(i%8==0)?0:1+i%(experts-1);
  count[0]=count[1]=0;count[2]=1;count[3]=32;
  B *act[2];float *out[2];CUfunction group[2],gate[2],down[2];
  int sm,blocks[2][2];
  OK(cudaDeviceGetAttribute(&sm,cudaDevAttrMultiProcessorCount,0));
  for(int j=0;j<2;j++){
    act[j]=alloc<B>(cap[j]*8*n+2*(1+cap[j]*8*17));
    out[j]=alloc<float>(cap[1]*8*h);
    group[j]=symbol(mod[j],"glm_routed_3_group");
    gate[j]=symbol(mod[j],"glm_routed_3_gate_up");
    down[j]=symbol(mod[j],"glm_routed_3_down");
    for(int d=0;d<2;d++){
      int active;
      OK(cuOccupancyMaxActiveBlocksPerMultiprocessor(&active,d?down[j]:gate[j],128,0));
      blocks[j][d]=std::min(256,active*sm);
    }
  }
  int *wide=alloc<int>(4);std::copy_n(count,4,wide);wide[3]=cap[1];
  auto run=[&](int j){
    auto c=j?wide:count;
    for(int base=0;base<cap[1];base+=cap[j]){
      call(group[j],1,128,c,ids+8*base,act[j]);
      call(gate[j],blocks[j][0],128,c,x+h*base,ids+8*base,map,bank,act[j]);
      call(down[j],blocks[j][1],128,c,act[j],ids+8*base,(float*)nullptr,map,bank,out[j]+8*h*base);
    }
  };
  run(0);run(1);same(out[0],out[1],cap[1]*8*h,"expert outputs");
  puts("Striped vs single prompt bitwise equal");
  measure("striped",run,2);
}
int main(int argc,char **argv){
  CHECK(argc==4||argc==5);cap[1]=atoi(argv[3]);timing=argc==5;
  CHECK(cap[1]>=32&&cap[1]<=128&&cap[1]%32==0);
  OK(cudaSetDevice(0));OK(cudaFree(nullptr));
  for(int i=0;i<2;i++)OK(cuModuleLoad(mod+i,argv[i+1]));
  int *c=alloc<int>(16);std::fill_n(c,16,0);c[2]=1;
  dense(c);routed();
  for(void *p:heap)OK(cudaFree(p));
  for(auto m:mod)OK(cuModuleUnload(m));
  OK(cudaDeviceReset());
}
