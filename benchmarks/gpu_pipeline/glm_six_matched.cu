// Offline SM121a differential probe for the TP2 32-row GLM artifacts.
// Args: prior rank, candidate rank, prior sampler, candidate sampler.
#include "glm_matched_probe.cuh"
#include <cstring>
#include <cstdint>
static CUmodule rank_mod[2], sampler[2];
struct Params {
  int mode,k;
  double temperature,p;
  uint64_t seed;
  int index,flags;
};
static_assert(sizeof(Params)==40);
template<class T> void equal(T *a,T *b,int n,const char *what) {
  OK(cudaDeviceSynchronize());
  for(int i=0;i<n;i++) if(memcmp(a+i,b+i,sizeof(T))) {
    fprintf(stderr,"%s differs at %d\n",what,i);
    exit(3);
  }
}
static bool timing;
template<class Op> void measure(const char *label,Op run) {
  if(!timing)return;
  cudaEvent_t a,b;
  OK(cudaEventCreate(&a));OK(cudaEventCreate(&b));
  for(int i=-1;i<5;i++){
    float us[2];
    for(int t=0;t<2;t++){
      int j=t^(i&1);
      OK(cudaEventRecord(a));
      for(int r=0;r<10;r++)run(j);
      OK(cudaEventRecord(b));OK(cudaEventSynchronize(b));
      float ms;OK(cudaEventElapsedTime(&ms,a,b));us[j]=ms*100;
    }
    if(i>=0)printf("%s %d %.4f %.4f us\n",label,i,us[0],us[1]);
  }
  OK(cudaEventDestroy(a));OK(cudaEventDestroy(b));
}
static void sampling() {
  constexpr int v=154880,n=262144,rows=3;
  int *ctrl=alloc<int>(2+rows*10);
  ctrl[0]=rows;ctrl[1]=0;
  int *res[2]; double *buf[2];
  for(int j=0;j<2;j++){
    res[j]=alloc<int>(2*rows);
    buf[j]=alloc<double>(rows*(v+n));
    for(int i=0;i<rows*n;i++) ((int*)buf[j])[2*i+1]=i%n;
  }
  int ks[]={31,32,33,2047,2048,2049,6144,154879,v};
  for(int k:ks){
    for(int r=0;r<rows;r++){
      ((Params*)(ctrl+2))[r]={1,k,1.,r==0?1.:0.973,42u+r,k,3};
      for(int j=0;j<2;j++){
        res[j][r*2]=res[j][r*2+1]=-1;
        for(int i=0;i<v;i++) {
          // Uniform, exact halfway ULP after one, and nonuniform tails.
          buf[j][n*rows+v*r+i]=r==0?1.:r==1?(i?0x1p-53:1.):1./(i+1.);
        }
      }
    }
    for(int j=0;j<2;j++)
      call(symbol(sampler[j],"luna_full_sampling_finish"),rows,256,ctrl,buf[j],res[j]);
    equal(res[0],res[1],rows*2,"sample");
    equal(buf[0]+rows*n,buf[1]+rows*n,rows*v,"checkpoints");
  }
  puts("CDF: 27 draws and all FP64 checkpoints match");
}
static B *values(int n) {
  B *x=alloc<B>(n);
  for(int i=0;i<n;i++)x[i]=float((i*73u%251)-125.f)/512.f;
  return x;
}
static void dense(int *c) {
  const int h=4096,f=h*4;
  auto x=values(32*f),w=values(h*h);
  float *p=alloc<float>(32*16);
  for(int i=0;i<32*16;i++)p[i]=(i%31+1)*.0125f;
  float *out[2]={alloc<float>(32*h),alloc<float>(32*h)};
  B *mixed[2]={alloc<B>(32*f),alloc<B>(32*f)};
  for(int r:{1,2,3,16,17,32}){
    c[3]=r;
    for(int j=0;j<2;j++)
      call(symbol(rank_mod[j],"glm_triple_recurrent_8_15"),1024,128,c,x,w,out[j]);
    equal(out[0],out[1],r*h,"KDA");
    for(int j=0;j<2;j++){
      std::fill_n(out[j],32+24*32,0.f);
      call(symbol(rank_mod[j],"glm_hyper_attn_1_deferred_post_pre"),128,256,c,p,p,x,x+32*h,mixed[j],w,out[j]);
    }
    equal(out[0],out[1],32+24*32,"HC controls");
    equal(mixed[0],mixed[1],r*f,"HC output");
  }
  c[3]=3;
  CUfunction k[2],hc[2];
  for(int j=0;j<2;j++){
    k[j]=symbol(rank_mod[j],"glm_triple_recurrent_8_15");
    hc[j]=symbol(rank_mod[j],"glm_hyper_attn_1_deferred_post_pre");
  }
  measure("KDA3",[&](int j){call(k[j],1024,128,c,x,w,out[j]);});
  measure("HC3",[&](int j){call(hc[j],128,256,c,p,p,x,x+32*h,mixed[j],w,out[j]);});
  puts("KDA + HC: 1/2/3/16/17/32 rows bitwise equal");
}
static void prefill(int *c) {
  constexpr int h=4096,i=1024,plane=2359312;
  auto src=alloc<unsigned char>(3*plane),packed=alloc<unsigned char>(3*plane);
  for(int j=0;j<3;j++){
    auto block=src+j*plane;
    for(int b=0;b<h*i/2;b++) block[b]=b*73u+(b>>4);
    memset(block+h*i/2,0x35,plane-h*i/2);
    *(float*)(block+plane-16)=0.015625f;
  }
  call(symbol(rank_mod[0],"glm_routed_3_prepare_bank"),256,256,src,packed);
  OK(cudaDeviceSynchronize());
  auto x=values(32*h);
  int *ids=alloc<int>(256),*map=alloc<int>(288);
  // Identical physical weights isolate scheduling. Include absent slots.
  for(int e=0;e<288;e++)map[e]=e%7?0:-1;
  B *act[2];float *out[2];CUfunction group[2],gate[2],down[2];
  int sm,blocks[2][2];
  OK(cudaDeviceGetAttribute(&sm,cudaDevAttrMultiProcessorCount,0));
  for(int j=0;j<2;j++){
    act[j]=alloc<B>(256*i+9000);out[j]=alloc<float>(256*h);
    group[j]=symbol(rank_mod[j],"glm_routed_3_group");
    gate[j]=symbol(rank_mod[j],"glm_routed_3_gate_up");
    down[j]=symbol(rank_mod[j],"glm_routed_3_down");
    for(int d=0;d<2;d++){
      int active;
      OK(cuOccupancyMaxActiveBlocksPerMultiprocessor(&active,d?down[j]:gate[j],128,0));
      blocks[j][d]=std::min(256,active*sm);
    }
  }
  auto launch=[&](int j){
    call(group[j],1,128,c,ids,act[j]);
    call(gate[j],blocks[j][0],128,c,x,ids,map,packed,act[j]);
    call(down[j],blocks[j][1],128,c,act[j],ids,(float*)nullptr,map,packed,out[j]);
  };
  for(int r:{3,5,17,32}){
    c[3]=r;
    for(int t=0;t<256;t++)ids[t]=t%8==0?0:1+t%73;
    launch(0);launch(1);
    equal(act[0],act[1],r*8*i,"gate");
    equal(out[0],out[1],r*8*h,"down");
  }
  measure("prompt32",launch);
  puts("Prefill: local and remote, full and partial groups match");
}
static void sparse(int *c) {
  auto ids=alloc<int>(1024),gens=alloc<int>(1024),valid=alloc<int>(16384);
  auto offsets=alloc<int>(2),seq=alloc<int>(32),pos=alloc<int>(32);
  offsets[0]=0;offsets[1]=1024;
  for(int i=0;i<1024;i++){ids[i]=i;gens[i]=1;}
  std::fill_n(valid,16384,1);std::fill_n(seq,32,0);
  auto q=values(32*32*512),keys=values(16384*512);
  auto packed=alloc<unsigned char>(4096*132);
  for(int i=0;i<4096;i++){
    memset(packed+132*i,i%60,128);
    ((float*)packed)[33*i+32]=0.01f;
  }
  auto indices=alloc<int>(32*2051);
  float *tmp[2]={alloc<float>(32*131072),alloc<float>(32*131072)};
  B *out[2]={alloc<B>(32*32*512),alloc<B>(32*32*512)};
  for(int r:{3,32}){
    c[3]=r;
    for(int i=0;i<r;i++)pos[i]=r==3?2049+i:8200+i;
    for(int j=0;j<2;j++){
      std::fill_n(tmp[j],32*131072,-10.f);
      call(symbol(rank_mod[j],j?"glm_sparse_3_attention_index_scores_v2":"glm_sparse_3_attention_index_scores"),j?2048:65536,128,
        c,pos,q,q,packed,valid,valid,valid,valid,indices,tmp[j],seq,offsets,ids,gens);
    }
    equal(tmp[0],tmp[1],32*131072,"score stripe");
    CHECK(tmp[1][2*131072]!=-10.f);
    if(r==3)CHECK(tmp[1][0]==-10.f);
    else CHECK(tmp[1][31*131072+2056]!=-10.f);
  }
  c[3]=3;
  for(int r=0;r<3;r++){
    pos[r]=115;
    auto a=indices+2051*r;
    std::fill_n(a,2051,-1);
    for(int i=0;i<106;i++)a[i]=i;
    if(r==1){a[11]=-1;a[2020]=11;}
    if(r==2)a[44]=43;
  }
  for(int j=0;j<2;j++){
    auto scratch=alloc<float>(1024*4102);
    call(symbol(rank_mod[j],"glm_sparse_3_attention_attention_retained_scores_v1"),
      1024,256,c,pos,valid,valid,q,keys,keys,indices,out[j],scratch,seq,offsets,ids,gens);
  }
  equal(out[0],out[1],32*32*512,"retained");
  CUfunction index[2];
  for(int j=0;j<2;j++)index[j]=symbol(rank_mod[j],j?"glm_sparse_3_attention_index_scores_v2":"glm_sparse_3_attention_index_scores");
  measure("shortIndex3",[&](int j){
    call(index[j],j?2048:65536,128,c,pos,q,q,packed,valid,valid,valid,valid,indices,tmp[j],seq,offsets,ids,gens);
  });
  puts("DSA: mixed threshold, multi-stripe, dense, hole and duplicate match");
}
int main(int argc,char **argv){
  CHECK(argc==5||argc==6);
  timing=argc==6;
  OK(cudaSetDevice(0));OK(cudaFree(nullptr));
  for(int j=0;j<2;j++){
    OK(cuModuleLoad(rank_mod+j,argv[j+1]));
    OK(cuModuleLoad(sampler+j,argv[j+3]));
  }
  int *c=alloc<int>(16);std::fill_n(c,16,0);c[2]=1;
  dense(c);sparse(c);sampling();prefill(c);
  for(void *p:heap)OK(cudaFree(p));
  for(auto m:rank_mod)OK(cuModuleUnload(m));
  for(auto m:sampler)OK(cuModuleUnload(m));
  OK(cudaDeviceReset());
}
