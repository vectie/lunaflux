// Offline comparison of two 64-row TP2 images, with startup excluded.
// nvcc -O2 -arch=sm_121a -std=c++17 -lineinfo glm_ranked_matched.cu -lcuda
#include "glm_matched_probe.cuh"
#include <cstring>

static CUmodule mod[2];
constexpr int cap[2]={64,64};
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
  auto x=values(64*4*h),w=values(h*h);
  auto packed=alloc<B>(h*h);
  OK(cudaMemcpy(packed,w,h*h*sizeof(B),cudaMemcpyDeviceToDevice));
  call(symbol(mod[1],"glm_triple_recurrent_8_15_k32_pack"),1024,256,packed);
  OK(cudaDeviceSynchronize());
  for(int col=0;col<h;col++)for(int k=0;k<h;k++){
    int p=col/4*4*h+k/32*128+col%4*32+(k/2%4)*8+(k/8%4)*2+k%2;
    CHECK(!memcmp(w+col*h+k,packed+p,sizeof(B)));
  }
  float *params=alloc<float>(24);
  for(int j=0;j<24;j++)params[j]=(j%7+1)*.125f;
  // A packed baseline needs its own freshly transformed buffer. Applying
  // either transform twice would no longer test the served dispatch.
  CUfunction old_pack;
  B *baseline=w;
  CUresult status=cuModuleGetFunction(&old_pack,mod[0],"glm_triple_recurrent_8_15_k32_pack");
  CHECK(status==CUDA_SUCCESS || status==CUDA_ERROR_NOT_FOUND);
  if(status==CUDA_SUCCESS){
    baseline=alloc<B>(h*h);
    OK(cudaMemcpy(baseline,w,h*h*sizeof(B),cudaMemcpyDeviceToDevice));
    call(old_pack,1024,256,baseline);
    same(baseline,packed,h*h,"packed layout");
  }
  CUfunction k[2],tail[2];
  float *out[2],*scratch[2],*mix[2];
  B *y[2];
  for(int j=0;j<2;j++){
    k[j]=symbol(mod[j],(j||baseline!=w)?"glm_triple_recurrent_8_15_k32":"glm_triple_recurrent_8_15");
    tail[j]=symbol(mod[j],"glm_hyper_ffn_0_tail_function_tree_tiles_v1");
    out[j]=alloc<float>(64*h);y[j]=alloc<B>(64*h*2);
    scratch[j]=alloc<float>(25*cap[j]);mix[j]=alloc<float>(64*36);
    for(int i=0;i<cap[j];i++)scratch[j][i]=1.f;
    for(int i=0;i<cap[j]*24;i++)scratch[j][cap[j]+i]=(i%17-8)*.25f;
  }
  auto proj=[&](int j){call(k[j],1024,128,c,x,j?packed:baseline,out[j]);};
  auto hc=[&](int j){
    call(tail[j],cap[j],256,c,x,scratch[j],params,params,mix[j],mix[j]+256,
      y[j],w,y[j]+64*h,mix[j]+1280);
  };
  for(int rows:{1,2,3,4,8,15,16,17,31,32,33,63,64}){
    c[3]=rows;
    for(int j=0;j<2;j++){proj(j);hc(j);}
    OK(cudaDeviceSynchronize());
    if(memcmp(out[0],out[1],rows*h*sizeof(float)))
      fprintf(stderr,"rows=%d first=%a / %a\n",rows,out[0][0],out[1][0]);
    same(out[0],out[1],rows*h,"KDA");
    same(y[0],y[1],rows*h,"collapse");
    same(y[0]+64*h,y[1]+64*h,rows*h,"RMS");
    same(mix[0],mix[1],rows*4,"post");
    same(mix[0]+256,mix[1]+256,rows*16,"initial");
    same(mix[0]+1280,mix[1]+1280,rows*16,"sinkhorn");
  }
  puts("KDA + HC bitwise equal");
  c[3]=2;measure("KDA2",proj);c[3]=3;measure("KDA3",proj);measure("HCtail3",hc);
  c[3]=30;measure("KDA30",proj);c[3]=64;measure("KDA64",proj);
}
static void ranked(int *c,bool query){
  const int k=query?1536:4096,n=query?4096:32,blocks=query?1024:8;
  auto x=values(k*64),w=values(k*n);
  auto a=alloc<B>(64*n),b=alloc<B>(64*n);
  int *positions=alloc<int>(64);
  auto old=symbol(mod[0],query?"glm_sparse_3_projection_index_q":"glm_sparse_3_projection_index_weights");
  auto next=symbol(mod[1],query?"glm_sparse_3_projection_index_q_ranked":"glm_sparse_3_projection_index_weights_ranked");
  auto run=[&](int j){
    if(j)call(next,blocks,128,c,x,w,b,positions);
    else call(old,blocks,128,c,x,w,a);
  };
  for(int rows:{1,2,3,16,33,64}){
    c[3]=rows;
    std::fill_n(positions,64,2051);
    std::fill_n(positions,rows,2050);
    memset(b,0x5a,64*n*sizeof(B));
    run(1);OK(cudaDeviceSynchronize());
    for(int i=0;i<rows*n*int(sizeof(B));i++) CHECK(((unsigned char*)b)[i]==0x5a);
    positions[rows/2]=2051;
    run(0);run(1);same(a,b,rows*n,"mixed/first ranked");
    std::fill_n(positions,rows,262143);
    run(0);run(1);same(a,b,rows*n,"last position");
  }
  puts("Prefix untouched and ranked rows bitwise equal");
  c[3]=3;std::fill_n(positions,3,94);
  measure(query?"DSAq3":"DSAw3",run);
  std::fill_n(positions,3,2051);
  measure(query?"DSAqLong3":"DSAwLong3",run);
}
int main(int argc,char **argv){
  CHECK(argc==3||argc==4);timing=argc==4;
  OK(cudaSetDevice(0));OK(cudaFree(nullptr));
  for(int i=0;i<2;i++)OK(cuModuleLoad(mod+i,argv[i+1]));
  int *c=alloc<int>(16);std::fill_n(c,16,0);c[2]=1;
  dense(c);ranked(c,true);ranked(c,false);
  for(void *p:heap)OK(cudaFree(p));
  for(auto m:mod)OK(cuModuleUnload(m));
  OK(cudaDeviceReset());
}
