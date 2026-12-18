// Offline TP2 replay. Supply the two unmodified TensorFold build artifacts
// and one LunaFlux cubin. No model data or dependency on TensorFold at runtime.
// nvcc -arch=sm_121a -O3 -lineinfo -std=c++17 glm_tp_matched.cu -lcuda
#include "glm_matched_probe.cuh"
int main(int argc,char** argv){
  CHECK(argc==4||argc==5);
  OK(cudaSetDevice(0));OK(cudaFree(nullptr));
  CUmodule m[3];for(int i=0;i<3;i++)OK(cuModuleLoad(m+i,argv[i+1]));
  const int H=4096,I=1024,S=8,E=24,D=2359312,span=D-16;
  auto tfpack=symbol(m[0],"tf_pack_fp4_experts");
  auto lfpack=symbol(m[2],"glm_routed_3_prepare_bank");
  auto group=symbol(m[2],"glm_routed_3_group");
  CUfunction gate[]={symbol(m[1],"_ZN16tf_nvfp4_experts19nvfp4_expert_kernelILi2ELi2ELi4EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi"),symbol(m[2],"glm_routed_3_gate_up")};
  CUfunction down[]={symbol(m[1],"_ZN16tf_nvfp4_experts19nvfp4_expert_kernelILi1ELi0ELi4EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi"),symbol(m[2],"glm_routed_3_down")};
  int sm;OK(cudaDeviceGetAttribute(&sm,cudaDevAttrMultiProcessorCount,0));
  auto resident=[&](CUfunction f){int n;OK(cuOccupancyMaxActiveBlocksPerMultiprocessor(&n,f,128,0));CHECK(n>0);return n*sm;};
  int lg=std::min(256,resident(gate[1])),ld=std::min(256,resident(down[1]));
  int tg=resident(gate[0]),td=resident(down[0]);
  auto bank=alloc<unsigned char>(E*3*D), lf=alloc<unsigned char>(E*3*D);
  auto gu=alloc<unsigned char>(E*2*span), dn=alloc<unsigned char>(E*span);
  auto ga=alloc<float>(2*E), da=alloc<float>(E);
  unsigned rng=4237;
  auto next=[&](){rng=rng*1664525u+1013904223u;return rng>>24;};
  for(int e=0;e<E;e++)for(int p=0;p<3;p++){
    auto codes=bank+(e*3+p)*D;
    for(int i=0;i<H*I/2;i++)codes[i]=next();
    for(int i=H*I/2;i<span;i++)codes[i]=0x28+next()%32;
    float a=p==0?1.f/128:1.f/64;
    if(p==2)da[e]=a;else ga[2*e+p]=a;
    *(float*)(codes+span)=a;
  }
  for(int e=0;e<E;e++){
    call(lfpack,256,256,bank+e*3*D,lf+e*3*D);
    for(int p=0;p<3;p++){
      int k=p==2?I:H,n=p==2?H:I;
      auto codes=bank+(e*3+p)*D;
      call(tfpack,dim3(k/32,n/32),144,codes,codes+H*I/2,p==2?dn+e*span:gu+e*2*span,n,k,0,k,p==2?1:2,p%2);
    }
  }
  OK(cudaDeviceSynchronize());
  auto x=alloc<B>(3*H);
  for(int j=0;j<3*H;j++)x[j]=B((int(next()%17)-8)/32.f);
  auto ids=alloc<int>(256),map=alloc<int>(288),items=alloc<int>(81),members=alloc<int>(27),counts=alloc<int>(5),nc=alloc<int>(4);
  for(int i=0;i<288;i++)map[i]=i;
  B* act[]={alloc<B>(27*I),alloc<B>(256*I+9000)};
  float* out[]={alloc<float>(27*H),alloc<float>(256*H)};
  cudaEvent_t begin,end;OK(cudaEventCreate(&begin));OK(cudaEventCreate(&end));
  for(auto shape:std::vector<std::pair<int,int>>{{1,8},{2,8},{2,13},{2,16},{3,8},{3,13},{3,17},{3,20},{3,24}}){
    int rows=shape.first, unique=shape.second;
    counts[3]=rows;nc[0]=unique+1;
    // 9th slot belongs to the shared expert. Its matmul runs elsewhere.
    int offset=0;
    for(int e=0;e<=unique;e++){
      int i=e==unique?8:e;
      items[3*e]=e==unique?288:e;items[3*e+1]=offset;
      if(e==unique){for(int r=0;r<rows;r++)members[offset++]=9*r+8;}
      else for(int j=i;j<rows*S;j+=unique){ids[j]=e;members[offset++]=j+j/8;}
      items[3*e+2]=offset-items[3*e+1];
    }
    CHECK(offset==9*rows);
    int max_items=9*rows+9*rows/16;
    int gg=std::min(tg,max_items*(I/32)/4),gd=std::min(td,max_items*(H/32)/4);
    call(group,1,128,counts,ids,act[1]);
    auto launch=[&](int a,int projection){
      if(!a){
        if(!projection)call(gate[0],gg,128,x,H,9,gu,ga,H/32,I/32,items,nc,members,act[0],I,10.f,288);
        else call(down[0],gd,128,act[0],I,0,dn,da,I/32,H/32,items,nc,members,out[0],H,10.f,288);
      }else{
        if(!projection)call(gate[1],lg,128,counts,x,ids,map,lf,act[1]);
        else call(down[1],ld,128,counts,act[1],ids,(float*)nullptr,map,lf,out[1]);
      }
    };
    for(int p=0;p<2;p++){
      launch(0,p);launch(1,p);OK(cudaDeviceSynchronize());
      float delta=0,peak=0;
      for(int j=0;j<rows*S;j++)for(int i=0;i<(p?H:I);i++){
        int k=j+j/S;
        float u=p?out[0][k*H+i]:float(act[0][k*I+i]);
        float v=p?out[1][j*H+i]:float(act[1][j*I+i]);
        CHECK(std::isfinite(u)&&std::isfinite(v));
        delta=fmaxf(delta,fabsf(u-v));peak=fmaxf(peak,fabsf(u));
      }
      printf("check %d %d %d %d %d %g %g\n",rows,unique,p,p?gd:gg,p?ld:lg,peak,delta);
      CHECK(peak>0 && delta<=0.003f);
      if(argc==5)continue;
      launch(0,p);launch(1,p);
      for(int t=0;t<5;t++){
        float times[2];
        for(int j=0;j<2;j++){
          int a=(t+j)%2;OK(cudaEventRecord(begin));
          for(int i=0;i<8;i++)launch(a,p);
          OK(cudaEventRecord(end));OK(cudaEventSynchronize(end));
          float ms;OK(cudaEventElapsedTime(&ms,begin,end));times[a]=125.f*ms;
        }
        printf("time %d %d %d %d %.3f %.3f\n",rows,unique,p,t,times[0],times[1]);
      }
    }
    OK(cudaDeviceSynchronize());
  }
  OK(cudaEventDestroy(begin));OK(cudaEventDestroy(end));
  for(auto p:heap)OK(cudaFree(p));for(auto mod:m)OK(cuModuleUnload(mod));
  OK(cudaDeviceReset());
}
