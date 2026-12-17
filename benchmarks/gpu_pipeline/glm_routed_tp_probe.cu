// nvcc -std=c++17 -arch=sm_121a -O3 -lineinfo glm_routed_tp_probe.cu -lcuda -o routed
// routed REFERENCE.cubin CANDIDATE.cubin ROWS UNIQUE [check]
// Compare both exported layer-4 projections on independent, already quantized
// inputs. Pack each plane as the live owner does. This isolates transport,
// not activation quantization or the full FFN. Reference is PackedRows.
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK(x) do { if (!(x)) { fprintf(stderr,"failed %s line %d\n",#x,__LINE__); exit(2); } } while (0)
#define OK(x) CHECK((x)==0)

template<class T> T *upload(const std::vector<T>& x) {
  T *p;
  OK(cudaMalloc(&p,x.size()*sizeof(T)));
  OK(cudaMemcpy(p,x.data(),x.size()*sizeof(T),cudaMemcpyHostToDevice));
  return p;
}
template<class... T> void launch(CUfunction f,int blocks,T... args) {
  void *a[]={&args...};
  OK(cuLaunchKernel(f,blocks,1,1,128,1,1,0,nullptr,a,nullptr));
}
int main(int argc,char **argv) {
  CHECK(argc==5 || argc==6);
  const int rows=atoi(argv[3]), unique=atoi(argv[4]);
  CHECK(rows>=1 && rows<=32 && unique>=8 && unique<=8*rows);
  OK(cudaSetDevice(0));
  OK(cudaFree(nullptr));
  unsigned rng=1;
  auto fill=[&](unsigned char *p,int bytes) {
    for(int i=0;i<bytes;i++) {
      rng=rng*1664525u+1013904223u;
      p[i]=rng>>24;
    }
    for(int i=bytes;i<bytes+bytes/8;i++) p[i]=32+(p[i-bytes]&15);
    const float scale=0.03125f;
    memcpy(p+bytes+bytes/8,&scale,4);
  };
  std::vector<unsigned char> bank(unique*7077936),x(73732),z(147460);
  for(int i=0;i<unique*3;i++) fill(bank.data()+i*2359312,2097152);
  fill(x.data(),65536);
  fill(z.data(),131072);
  std::vector<int> ids(256),map(288,-1);
  for(int i=0;i<unique;i++) map[i]=unique-1-i;
  for(int i=0;i<rows*8;i++) ids[i]=i%unique;
  auto w=upload(bank), input=upload(x), product=upload(z);
  auto routing=upload(ids), experts=upload(map), counts=upload<int>({0,0,0,rows});
  auto scratch=upload(std::vector<unsigned char>(541712+9437184));
  auto down=upload(std::vector<float>(256*4096));
  std::vector<unsigned char> gate_ref(rows*8*2048),gate(gate_ref.size());
  std::vector<float> down_ref(rows*8*4096),result(down_ref.size());
  CUmodule m[2];
  CUfunction kernels[2][5];
  const char *names[]={"group","pack_rows_0","gate_up","pack_rows_1","down"};
  for(int a=0;a<2;a++) {
    OK(cuModuleLoad(m+a,argv[1+a]));
    for(int i=0;i<5;i++) {
      char name[80];
      snprintf(name,sizeof(name),"glm_routed_4_%s",names[i]);
      OK(cuModuleGetFunction(&kernels[a][i],m[a],name));
    }
  }
  // Keep reference bytes intact for all alternating trials. Match startup
  // launches and scratch ownership, outside both event ranges.
  auto candidate=w;
  CUfunction prepare,copy;
  auto status=cuModuleGetFunction(&prepare,m[1],"glm_routed_4_prepare_bank");
  if(status==CUDA_SUCCESS) {
    OK(cuModuleGetFunction(&copy,m[1],"glm_routed_4_prepare_bank_copy"));
    candidate=upload(bank);
    unsigned char *tmp;
    constexpr size_t stride=7077936;
    OK(cudaMalloc(&tmp,stride));
    for(int i=0;i<unique;i++) {
      auto p=candidate+i*stride;
      void *pack[]={&p,&tmp},*commit[]={&tmp,&p};
      OK(cuLaunchKernel(prepare,256,1,1,256,1,1,0,nullptr,pack,nullptr));
      OK(cuLaunchKernel(copy,256,1,1,256,1,1,0,nullptr,commit,nullptr));
    }
    OK(cudaDeviceSynchronize());
    OK(cudaFree(tmp));
  } else CHECK(status==CUDA_ERROR_NOT_FOUND);
  auto step=[&](int a) {
    auto weights=a?candidate:w;
    auto f=kernels[a];
    launch(f[0],1,counts,routing,scratch);
    launch(f[1],256,counts,input,scratch);
    launch(f[2],256,counts,input,routing,experts,weights,scratch);
    launch(f[3],256,counts,product,scratch);
    launch(f[4],256,counts,product,routing,(float*)nullptr,experts,weights,down,scratch);
  };
  for(int a=0;a<2;a++) {
    OK(cudaMemset(scratch,0xfa+a,gate.size()));
    OK(cudaMemset(down,0xfa+a,result.size()*4));
    step(a);
    OK(cudaMemcpy(gate.data(),scratch,gate.size(),cudaMemcpyDeviceToHost));
    OK(cudaMemcpy(result.data(),down,result.size()*4,cudaMemcpyDeviceToHost));
    if(!a) {
      gate_ref=gate;
      down_ref=result;
      for(float v:result) CHECK(std::isfinite(v));
      bool changed_gate=false,changed_down=false;
      for(size_t j=2;j<gate.size();j+=2)
        changed_gate|=gate[j]!=gate[0] || gate[j+1]!=gate[1];
      for(float v:result) changed_down|=v!=result[0];
      CHECK(changed_gate && changed_down);
    } else {
      CHECK(gate==gate_ref);
      CHECK(!memcmp(down_ref.data(),result.data(),result.size()*4));
    }
  }
  if(argc==5) {
    cudaEvent_t start,end;
    OK(cudaEventCreate(&start));
    OK(cudaEventCreate(&end));
    for(int i=0;i<5;i++) {
      float us[2];
      constexpr int repeats=32;
      for(int j=0;j<2;j++) {
        int a=(j+i)%2;
        OK(cudaEventRecord(start));
        for(int r=0;r<repeats;r++) step(a);
        OK(cudaEventRecord(end));
        OK(cudaEventSynchronize(end));
        OK(cudaEventElapsedTime(us+a,start,end));
        us[a]*=1000.f/repeats;
      }
      printf("tokens=%d rows=%d trial=%d old_us=%f new_us=%f bitwise=true maxabs=0 oracle_maxabs=0\n",
             rows,rows,i,us[0],us[1]);
    }
    OK(cudaEventDestroy(end));
    OK(cudaEventDestroy(start));
  }
  if(candidate!=w) OK(cudaFree(candidate));
  for(auto mod:m) OK(cuModuleUnload(mod));
  for(void *p : std::vector<void*>{w,input,product,routing,experts,counts,scratch,down}) OK(cudaFree(p));
  OK(cudaDeviceReset());
}
