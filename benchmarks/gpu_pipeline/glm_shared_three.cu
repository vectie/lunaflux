// Exported TP2 shared experts. Launch the actual group → gate/up → down
// chain, including inactive CTAs. Compare all live intermediate bits.
#include "glm_matched_probe.cuh"
#include <cstring>

int main(int argc,char **argv){
  CHECK(argc==3 || (argc==4 && !strcmp(argv[3],"time")));
  OK(cudaSetDevice(0));
  OK(cudaFree(nullptr));
  constexpr int R=64,H=4096,I=1024;
  CUmodule modules[2];
  CUfunction group[2],gate[2],down[2];
  B *act[2];float *partial[2];
  for(int i=0;i<2;i++){
    OK(cuModuleLoad(modules+i,argv[i+1]));
    group[i]=symbol(modules[i],"glm_shared_3_group");
    gate[i]=symbol(modules[i],"glm_shared_3_gate_up");
    down[i]=symbol(modules[i],"glm_shared_3_down");
    act[i]=alloc<B>(R*I+2*(1+R*17));
    partial[i]=alloc<float>(R*H);
  }
  auto ctl=alloc<int>(8),ids=alloc<int>(R),map=alloc<int>(1);
  auto x=alloc<B>(R*H),bank=alloc<B>(3*H*I);
  auto weights=alloc<float>(R);
  unsigned state=85;
  auto sample=[&](){state=1664525u*state+1013904223u;
    return B((int((state>>8)%509)-254)/4096.f);};
  for(int i=0;i<R*H;i++)x[i]=sample();
  for(int i=0;i<3*H*I;i++)bank[i]=sample();
  for(int i=0;i<R;i++){ids[i]=0;weights[i]=1.f;}
  memset(ctl,0,32);
  auto run=[&](int j){
    call(group[j],1,128,ctl,ids,act[j]);
    call(gate[j],1024,128,ctl,x,ids,map,bank,act[j]);
    call(down[j],4096,128,ctl,act[j],ids,weights,map,bank,partial[j]);
  };
  cudaEvent_t a,b;OK(cudaEventCreate(&a));OK(cudaEventCreate(&b));
  bool ok=true;
  for(int scenario:{0,1,2,4,16,17,64,3,-1,-2,-3}){
    const int r=scenario<0?3:scenario;
    ctl[3]=r;map[0]=scenario==-1?-1:0;ids[2]=scenario==-2?1:0;
    if(scenario==-3){
      const unsigned short special[]={0xff80,0x7f80,0x7fc1,0xffff};
      for(int p=0;p<3;p++)memcpy(bank+p*H*I,special,sizeof(special));
    }
    for(int j=0;j<2;j++){
      OK(cudaMemset(act[j],0x21+j,R*I*sizeof(B)));
      OK(cudaMemset(partial[j],0x32+j,R*H*sizeof(float)));
      run(j);
    }
    OK(cudaDeviceSynchronize());
    int mismatch=0;
    for(int i=0;i<r*H;i++)if(memcmp(partial[0]+i,partial[1]+i,sizeof(float))){
      if(mismatch<3)fprintf(stderr,"scenario=%d cell=%d base=%a candidate=%a\n",
        scenario,i,partial[0][i],partial[1][i]);
      mismatch++;
    }
    if(memcmp(act[0],act[1],r*I*sizeof(B))||mismatch){
      fprintf(stderr,"scenario=%d different_down=%d same_gate=%d\n",scenario,mismatch,
        !memcmp(act[0],act[1],r*I*sizeof(B)));
      ok=false;continue;
    }
    printf("equal %d\n",scenario);
    if(argc==3 || scenario<2 || scenario>4)continue;
    for(int round=-1;round<8;round++){
      float ms[2];
      for(int side=0;side<2;side++){
        int j=side^(round&1);
        OK(cudaEventRecord(a));
        for(int i=0;i<40;i++)run(j);
        OK(cudaEventRecord(b));OK(cudaEventSynchronize(b));
        OK(cudaEventElapsedTime(ms+j,a,b));
      }
      if(round>=0)printf("paired %d %d %.3f %.3f us\n",r,round,ms[0]*25,ms[1]*25);
    }
  }
  OK(cudaEventDestroy(a));OK(cudaEventDestroy(b));
  for(auto p:heap)OK(cudaFree(p));
  for(auto m:modules)OK(cuModuleUnload(m));
  OK(cudaDeviceReset());
  return ok?0:1;
}
