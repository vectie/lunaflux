// Compare active grouping metadata, gate, down, join and BF16 publication
// with two deployed 64-row TP2 modules. No service or model weights needed.
#include "glm_matched_probe.cuh"
#include <cstring>
static void bits(void *a,void *b,size_t n){
  CHECK(memcmp(a,b,n)==0);
}
int main(int argc,char **argv){
  CHECK(argc==3||argc==4);
  const bool stages=argc==4 && !strcmp(argv[3],"stages");
  CHECK(argc==3 || stages || !strcmp(argv[3],"time"));
  OK(cudaSetDevice(0));OK(cudaFree(nullptr));
  constexpr int R=64,H=4096,I=1024,S=8,N=R*S,BYTES=7077936;
  CUmodule mod[2];
  CUfunction group[2],gate[2],down[2],join[2],publish[2];
  B *act[2],*out[2];float *prod[2],*joined[2];
  int blocks[2][2],sm;
  OK(cudaDeviceGetAttribute(&sm,cudaDevAttrMultiProcessorCount,0));
  for(int j=0;j<2;j++){
    OK(cuModuleLoad(mod+j,argv[j+1]));
    group[j]=symbol(mod[j],"glm_routed_3_group");
    gate[j]=symbol(mod[j],"glm_routed_3_gate_up");
    down[j]=symbol(mod[j],"glm_routed_3_down");
    join[j]=symbol(mod[j],"glm_moe_combine_3_local_f32");
    publish[j]=symbol(mod[j],"glm_moe_combine_3_publish_f32");
    for(int d=0;d<2;d++){
      int active;
      OK(cuOccupancyMaxActiveBlocksPerMultiprocessor(&active,d?down[j]:gate[j],128,0));
      blocks[j][d]=std::min(256,sm*active);
      printf("grid module=%d stage=%d sm=%d resident=%d blocks=%d\n",j,d,sm,active,blocks[j][d]);
    }
    act[j]=alloc<B>(N*I+2*(1+N*17));out[j]=alloc<B>(R*H);
    prod[j]=alloc<float>(N*H);joined[j]=alloc<float>(R*H);
    memset(act[j],0x35+j,N*I*2+4*(1+N*17));
    memset(prod[j],0x21+j,N*H*4);
  }
  auto counts=alloc<int>(8),ids=alloc<int>(N),map=alloc<int>(288);
  auto x=alloc<B>(R*H);
  auto w=alloc<float>(N),shared=alloc<float>(R*H);
  // Exercise both physical layouts. Prepare into scratch then copy back,
  // exactly like startup, including the odd (16 mod 32) expert offsets.
  unsigned char *packed[2]={alloc<unsigned char>(BYTES*24),alloc<unsigned char>(BYTES*24)};
  auto tmp=alloc<unsigned char>(BYTES);
  unsigned rnd=103;
  auto next=[&](){rnd=1664525*rnd+1013904223;return rnd;};
  for(int i=0;i<R*H;i++){x[i]=B((int(next()%101)-50)/256.f);shared[i]=(int(next()%71)-35)/128.f;}
  for(int i=0;i<N;i++)w[i]=(next()%1000+1)/8192.f;
  for(int i=0;i<288;i++)map[i]=i%24;
  for(int i=0;i<24;i++){
    auto a=packed[0]+i*BYTES;
    for(int n=0;n<3;n++){
      auto p=a+n*(BYTES/3);
      for(int k=0;k<2097152;k++)p[k]=next()>>24;
      for(int k=2097152;k<2359296;k++)p[k]=0x30+(next()%10);
      memset(p+2359296,0,16);
      *(float*)(p+2359296)=(n+1)*.015625f;
    }
  }
  memcpy(packed[1],packed[0],BYTES*24);
  for(int j=0;j<2;j++){
    auto prep=symbol(mod[j],"glm_routed_3_prepare_bank");
    auto copy=symbol(mod[j],"glm_routed_3_prepare_bank_copy");
    for(int i=0;i<24;i++){
      auto dest=packed[j]+i*BYTES;
      call(prep,256,256,dest,tmp);
      call(copy,256,256,tmp,dest);
    }
    OK(cudaDeviceSynchronize());
  }
  // Bracket the actual consecutive projections, preserving activation and
  // cache state. Do not inject stage events into the end-to-end timing.
  constexpr int reps=10;
  cudaEvent_t stamp[reps][3];
  if(stages)for(auto &row:stamp)for(auto &e:row)OK(cudaEventCreate(&e));
  auto run=[&](int j,cudaEvent_t *mark=nullptr){
    call(group[j],1,128,counts,ids,act[j]);
    if(mark)OK(cudaEventRecord(mark[0]));
    call(gate[j],blocks[j][0],128,counts,x,ids,map,packed[j],act[j]);
    if(mark)OK(cudaEventRecord(mark[1]));
    call(down[j],blocks[j][1],128,counts,act[j],ids,w,map,packed[j],prod[j]);
    if(mark)OK(cudaEventRecord(mark[2]));
    call(join[j],1024,256,counts,ids,w,prod[j],shared,joined[j]);
    call(publish[j],1024,256,counts,joined[j],out[j]);
  };
  cudaEvent_t a,b;OK(cudaEventCreate(&a));OK(cudaEventCreate(&b));
  for(auto [r,u]:std::vector<std::pair<int,int>>{{64,24},{3,24},{3,1},{0,0},{2,8},{1,8},{4,1},{5,3},{30,19},
      {3,17},{3,18},{3,19},{3,20},{3,21},{3,22},{3,23},{3,8}}){
    counts[3]=r;
    for(int n=0;n<r*S;n++)ids[n]=(n*37%u)*11%288;
    if(r==5){ids[1]=-1;ids[3]=288;}
    run(0);run(1);OK(cudaDeviceSynchronize());
    int *m=(int*)(act[0]+N*I),*p=(int*)(act[1]+N*I);
    CHECK(m[0]>=0&&m[0]<=r*S&&m[0]==p[0]);
    bits(m+1,p+1,m[0]*4);bits(m+1+N,p+1+N,m[0]*16*4);
    bits(act[0],act[1],r*S*I*2);bits(prod[0],prod[1],r*S*H*4);
    bits(joined[0],joined[1],r*H*4);bits(out[0],out[1],r*H*2);
    printf("equal %d %d groups=%d\n",r,u,m[0]);
    if(argc!=4 || r!=3 || u==1)continue;
    for(int t=-1;t<5;t++){
      float timing[2],part[2][2]={};
      for(int k=0;k<2;k++){
        int j=k^(t&1);
        OK(cudaEventRecord(a));
        for(int z=0;z<reps;z++)run(j,stages?stamp[z]:nullptr);
        OK(cudaEventRecord(b));OK(cudaEventSynchronize(b));
        OK(cudaEventElapsedTime(&timing[j],a,b));
        if(stages)for(auto &row:stamp)for(int d=0;d<2;d++){
          float ms;
          OK(cudaEventElapsedTime(&ms,row[d],row[d+1]));
          part[j][d]+=ms*(1000.f/reps);
        }
      }
      if(t<0)continue;
      if(stages)printf("stages %d %d %.3f %.3f %.3f %.3f us\n",u,t,
        part[0][0],part[1][0],part[0][1],part[1][1]);
      else printf("paired %d %d %.3f %.3f us\n",u,t,
        timing[0]*(1000.f/reps),timing[1]*(1000.f/reps));
    }
  }
  if(stages)for(auto &row:stamp)for(auto e:row)OK(cudaEventDestroy(e));
  OK(cudaEventDestroy(a));OK(cudaEventDestroy(b));
  for(auto ptr:heap)OK(cudaFree(ptr));
  for(auto m:mod)OK(cuModuleUnload(m));
  OK(cudaDeviceReset());
}
