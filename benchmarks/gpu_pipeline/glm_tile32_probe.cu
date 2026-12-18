// nvcc -O3 -lineinfo -std=c++17 -arch=sm_121a glm_tile32_probe.cu -lcuda -o tile
// tile trio/rank0.cubin tile32/rank0.cubin rows unique [check]
// -DLF_COMPARE_PACKED: each module prepares its own K32 bank from the same input.
// -DLF_COMPARE_INTERLEAVED: verify the candidate's K32 pairs and occupancy.
// Layer 3, TP2 local. Include grouping, both projections and combine.
// Synthetic inputs use discrete signed magnitudes and exact block scales.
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
  CHECK(argc==5||argc==6);
  int rows=atoi(argv[3]),unique=atoi(argv[4]);
  CHECK(rows>0 && rows<=32 && unique>=8 && unique<=8*rows);
  OK(cudaSetDevice(0));OK(cudaFree(nullptr));
  CUmodule mod[2];
  CUfunction group[2],gate[2],down[2],combine[2];
  for(int a=0;a<2;a++){
    OK(cuModuleLoad(mod+a,argv[a+1]));
    group[a]=sym(mod[a],"glm_routed_3_group");
    gate[a]=sym(mod[a],"glm_routed_3_gate_up");
    down[a]=sym(mod[a],"glm_routed_3_down");
    combine[a]=sym(mod[a],"glm_routed_3_combine");
  }
  constexpr int stride=7077936;
  auto bank=buf<unsigned char>(stride*unique),packed=buf<unsigned char>(stride*unique);
  auto reference=bank;
#ifdef LF_COMPARE_PACKED
  reference=buf<unsigned char>(stride*unique);
#endif
  int grid[2][2]={{256,256},{256,256}};
#ifdef LF_COMPARE_INTERLEAVED
  int sms;
  OK(cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,0));
  for(int i=0;i<2;i++){
    CUdeviceptr ptr;size_t bytes;int active;
    OK(cuModuleGetGlobal(&ptr,&bytes,mod[1],i?"lf_grid_glm_routed_3_down":"lf_grid_glm_routed_3_gate_up"));
    CHECK(bytes==1);
#ifdef LF_COMPARE_DOWN_PAIRS
    OK(cuOccupancyMaxActiveBlocksPerMultiprocessor(&active,i?down[0]:gate[0],128,0));
    CHECK(active>0);
    if(active*sms<256)grid[0][i]=active*sms;
#endif
    OK(cuOccupancyMaxActiveBlocksPerMultiprocessor(&active,i?down[1]:gate[1],128,0));
    CHECK(active>0);
    if(active*sms<256)grid[1][i]=active*sms;
    fprintf(stderr,"projection=%d sms=%d active=%d grid=%d\n",i,sms,active,grid[1][i]);
  }
#endif
  auto tmp=buf<unsigned char>(stride);
  unsigned state=12347;
  auto next=[&](){state=1664525u*state+1013904223u;return state>>24;};
  for(int i=0;i<unique*3;i++){
    auto p=bank+i*2359312;
    for(int j=0;j<2097152;j++)p[j]=next();
    for(int j=0;j<262144;j++){
#ifdef LF_SCALE_MANTISSA
      p[2097152+j]=0x28+(next()%32);
#else
      p[2097152+j]=0x28+(next()%4)*8;
#endif
    }
    *(float*)(p+2359296)=1.f/64;
#ifdef LF_COMPARE_INTERLEAVED
    if(i%3==0)*(float*)(p+2359296)=1.f/128;
#endif
  }
  for(int a=reference==bank?1:0;a<2;a++){
    auto prep=sym(mod[a],"glm_routed_3_prepare_bank");
    auto copy=sym(mod[a],"glm_routed_3_prepare_bank_copy");
    for(int e=0;e<unique;e++){
      run(prep,256,256,bank+e*stride,tmp);
      run(copy,256,256,tmp,(a?packed:reference)+e*stride);
    }
  }
  OK(cudaDeviceSynchronize());
#ifdef LF_COMPARE_INTERLEAVED
  CHECK(reference!=bank);
  for(int e=0;e<unique;e++){
    auto r=reference+e*stride,p=packed+e*stride;
    constexpr int span=2359296,step=span+16;
#ifdef LF_COMPARE_DOWN_PAIRS
    CHECK(!memcmp(r,p,2*step));
    r+=2*step;p+=2*step;
    for(int i=0;i<span;i+=576){
      CHECK(!memcmp(r+i,p+i,512));
      for(int g=0;g<8;g++)for(int h=0;h<2;h++)for(int j=0;j<4;j++)
        CHECK(p[i+512+8*g+4*h+j]==r[i+512+16*(g/2)+8*h+2*j+g%2]);
    }
    CHECK(!memcmp(r+span,p+span,16));
#else
    for(int i=0;i<span;i+=576){
      CHECK(!memcmp(r+i,p+2*i,576));
      CHECK(!memcmp(r+step+i,p+2*i+576,576));
    }
    CHECK(!memcmp(r+span,p+2*span,16));
    CHECK(!memcmp(r+step+span,p+step+span,16+step));
#endif
  }
#endif
  auto c=buf<int>(5);c[3]=rows;
  auto x=buf<B>(32*4096);
  auto ids=buf<int>(256),map=buf<int>(288);
  auto mix=buf<float>(256);
  for(int i=0;i<256;i++){ids[i]=i%unique;mix[i]=(1+i%8)/64.f;}
  for(int i=0;i<288;i++)map[i]=i<unique?unique-i-1:-1;
  for(int i=0;i<4096*32;i++)x[i]=B((int(next()%17)-8)/32.f);
  B* act[2];float *part[2],*out[2];
  for(int i=0;i<2;i++){
    act[i]=buf<B>(256*1024+9000);
    part[i]=buf<float>(256*4096);out[i]=buf<float>(32*4096);
  }
  auto step=[&](int a){
#ifdef LF_COMPARE_PACKED
    constexpr int mixed=0;
#else
    constexpr int mixed=1;
#endif
    auto b=a?packed:reference;
    run(group[a],1,128,c,ids,act[a]);
    run(gate[a],(a||!mixed)?grid[a][0]:4096,128,c,x,ids,map,b,act[a]);
    run(down[a],(a||!mixed)?grid[a][1]:16384,128,c,act[a],ids,mix,map,b,part[a]);
    run(combine[a],512,256,c,ids,part[a],out[a],mix);
  };
  step(0);step(1);OK(cudaDeviceSynchronize());
  float delta=0;
  auto compare=[&](float l,float r){
    CHECK(std::isfinite(l)&&std::isfinite(r)); delta=fmaxf(delta,fabsf(l-r));
  };
  for(int i=0;i<rows*8192;i++)compare(float(act[0][i]),float(act[1][i]));
  for(int i=0;i<rows*32768;i++)compare(part[0][i],part[1][i]);
  for(int i=0;i<rows*4096;i++)compare(out[0][i],out[1][i]);
  fprintf(stderr,"rows=%d unique=%d delta=%g\n",rows,unique,delta);
  CHECK(delta<=0.003f);
  // Independent first output of every row and slot, in checkpoint order.
  auto dot=[&](int job,int p,int col,B *values){
    int K=p==2?1024:4096;
    int e=map[ids[job]];
    auto plane=bank+e*stride+p*2359312;
    double total=0;
    const float lut[]={0,.5,1,1.5,2,3,4,6};
    for(int j=0;j<K;j++){
      int at=col*K+j;
      unsigned b=plane[at/2]>>((j%2)*4);
      unsigned code=plane[2097152+at/16];
      float scale=ldexpf(1.f+(code%8)/8.f,int(code/8)-7);
      total+=float(values[j])*lut[b&7]*(b&8?-scale:scale);
    }
    return float(total*(*(float*)(plane+2359296)));
  };
  float oracle=0;
  for(int i=0;i<rows*8;i++){
    int col=i%1024;
    float g=B(dot(i,0,col,x+(i/8)*4096)),u=B(dot(i,1,col,x+(i/8)*4096));
    float y=B(float(B(g/(1+expf(-g))))*u);
    oracle=fmaxf(oracle,fabsf(y-float(act[1][i*1024+col])));
    oracle=fmaxf(oracle,fabsf(dot(i,2,col,act[1]+1024*i)-part[1][4096*i+col]));
  }
  CHECK(oracle<=.003f);
#ifdef LF_COMPARE_PACKED
  CHECK(delta==0);
  CHECK(!memcmp(act[0],act[1],rows*8192*sizeof(B)));
  CHECK(!memcmp(part[0],part[1],rows*32768*sizeof(float)));
  CHECK(!memcmp(out[0],out[1],rows*4096*sizeof(float)));
#endif
  if(argc==5){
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
      printf("tokens=%d rows=%d trial=%d old_us=%f new_us=%f bitwise=%s maxabs=%g oracle_maxabs=%g\n",rows,rows,t,us[0],us[1],delta==0?"true":"false",delta,oracle);
    }
    OK(cudaEventDestroy(end));OK(cudaEventDestroy(begin));
  }
  for(auto p:owned)OK(cudaFree(p));
  for(auto m:mod)OK(cuModuleUnload(m));
  OK(cudaDeviceReset());
}
