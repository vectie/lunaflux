// TP2 GLM paired-decode probe. Use the actual linked rank images, including
// their startup packers. Never measure a shortened or reconstructed kernel.
#include "glm_matched_probe.cuh"
#include <cstring>

static void fill(B *p, size_t n, unsigned seed) {
  for (size_t i=0;i<n;i++) {
    seed=1664525u*seed+1013904223u;
    p[i]=__float2bfloat16_rn((int(seed>>23)-256)/1024.f);
  }
}

template<class F> static void paired(const char *name,int rows,int history,F exec) {
  cudaEvent_t a,b;
  OK(cudaEventCreate(&a)); OK(cudaEventCreate(&b));
  for(int j=0;j<2;j++) exec(j);
  OK(cudaDeviceSynchronize());
  for(int round=0;round<6;round++) {
    float times[2]={};
    for(int k=0;k<2;k++){
      const int j=(round&1)^k;
      OK(cudaEventRecord(a));
      for(int i=0;i<12;i++) exec(j);
      OK(cudaEventRecord(b)); OK(cudaEventSynchronize(b));
      OK(cudaEventElapsedTime(&times[j],a,b));
    }
    printf("%s %d %d %d %.4f %.4f\n",name,rows,history,round,
           times[0]*1000/12,times[1]*1000/12);
  }
  OK(cudaEventDestroy(a)); OK(cudaEventDestroy(b));
}

int main(int argc,char **argv) {
  CHECK(argc==3||argc==4);
  const bool timing=argc==4&&!strcmp(argv[3],"time");
  CHECK(argc==3||timing);
  OK(cudaSetDevice(0)); OK(cudaFree(nullptr));
  constexpr int H=4096, Max=64, D=512, Heads=32, S=2051, Keys=2064;
  auto counts=alloc<int>(4);
  auto x=alloc<B>(Max*H);
  fill(x,Max*H,13);
  CUmodule mod[2]; CUfunction kda[2],dsa[2];
  B *weights[2],*y[2]; float *partial[2];
  for(int j=0;j<2;j++){
    OK(cuModuleLoad(mod+j,argv[j+1]));
    kda[j]=symbol(mod[j],"glm_triple_recurrent_0_15_k32");
    dsa[j]=symbol(mod[j],"glm_sparse_3_attention_attention_retained_scores_v1");
    weights[j]=alloc<B>(H*H);
    fill(weights[j],H*H,991);
    partial[j]=alloc<float>(Max*H);
    y[j]=alloc<B>(Max*Heads*D);
    call(symbol(mod[j],"glm_triple_recurrent_0_15_k32_pack"),H/4,128,weights[j]);
    OK(cudaDeviceSynchronize());
  }
  CHECK(!memcmp(weights[0],weights[1],H*H*sizeof(B)));
  std::fill_n(counts,4,0); counts[2]=1;
  auto proj=[&](int j){call(kda[j],H/8,128,counts,x,weights[j],partial[j]);};
  for(int rows:{1,2,3,4,16,64}){
    counts[3]=rows;
    for(int j=0;j<2;j++){
      OK(cudaMemset(partial[j],0x55+j,Max*H*sizeof(float)));
      proj(j);
    }
    OK(cudaDeviceSynchronize());
    CHECK(!memcmp(partial[0],partial[1],rows*H*sizeof(float)));
    printf("equal KDA rows=%d\n",rows);
    if(timing&&rows<=3) paired("kda",rows,0,proj);
  }
  auto q=alloc<B>(Max*Heads*D),key=alloc<B>(Keys*D),value=alloc<B>(Keys*D);
  fill(q,Max*Heads*D,29); fill(key,Keys*D,11); fill(value,Keys*D,17);
  auto seq=alloc<int>(Max),pos=alloc<int>(Max),selected=alloc<int>(Max*S);
  auto valid=alloc<int>(Keys),ids=alloc<int>(Keys/16),gen=alloc<int>(Keys/16);
  auto offsets=alloc<int>(2),history=alloc<int>(1);
  auto scratch=alloc<float>(Max*Heads*S*2);
  std::fill_n(seq,Max,0);std::fill_n(valid,Keys,7);
  offsets[0]=0; offsets[1]=Keys/16;
  for(int i=0;i<Keys/16;i++){ids[i]=Keys/16-1-i;gen[i]=7;}
  auto attend=[&](int j){
    call(dsa[j],Max*Heads,256,counts,pos,history,valid,q,key,value,
         selected,y[j],scratch,seq,offsets,ids,gen);
  };
  counts[3]=3;
  for(int length:{1,94,133,255,256,257,512,1024,2051,-1,-2,-3}){
    const int n=length>0?length:94;
    *history=n;
    for(int r=0;r<3;r++){
      pos[r]=n-1;
      for(int i=0;i<S;i++)selected[r*S+i]=i<n?n-1-i:-1;
      if(length==-1)selected[r*S+6]=-1;
      if(length==-2)selected[r*S+9]=selected[r*S+8];
      if(length==-3)selected[r*S+9]=n;
    }
    for(int j=0;j<2;j++){
      OK(cudaMemset(y[j],0x25+j,Max*Heads*D*sizeof(B)));
      attend(j);
    }
    OK(cudaDeviceSynchronize());
    CHECK(!memcmp(y[0],y[1],Max*Heads*D*sizeof(B)));
    const auto words=reinterpret_cast<unsigned short*>(y[1]);
    CHECK(std::any_of(words,words+3*Heads*D,[](unsigned short v){return v!=0;})==(length>=-1));
    printf("equal DSA history=%d\n",length);
    if(timing&&length>0) paired("dsa",3,length,attend);
  }
  for(void *p:heap) OK(cudaFree(p));
  for(auto m:mod) OK(cuModuleUnload(m));
  OK(cudaDeviceReset());
}
