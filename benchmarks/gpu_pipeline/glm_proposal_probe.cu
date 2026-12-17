// Synthetic arithmetic and boundary probes. No customer data, model weights
// or NCCL communicator. Compile AOT for the same architecture as heads.cu.
#include "../../kernels/glm_proposal/heads.cu"
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <initializer_list>
#define OK(x) do {cudaError_t e=(x); if(e!=cudaSuccess){fprintf(stderr,"%d %s\n",__LINE__,cudaGetErrorString(e));exit(2);}}while(0)
#define CHECK(x) do {if(!(x)){fprintf(stderr,"check failed: %d\n",__LINE__);exit(3);}}while(0)
template<class T> T *buf(size_t n){
  T*x=nullptr; OK(cudaMallocManaged(&x,n*sizeof(T)));OK(cudaMemset(x,0,n*sizeof(T)));OK(cudaDeviceSynchronize());return x;
}
int main(){
  auto c=buf<int>(36);
  B *x=buf<B>(32768*2),*y=buf<B>(20480*2),*w=buf<B>(32768);
  B *ring=buf<B>(2048*2048);
  for(int i=0;i<4096;i++)w[i]=B((i%19-8)*.0625f);
  for(int i=0;i<32*512;i++)x[i]=B((i%23-10)*.25f);
  for(int rows:{1,2,3,31,32}){
    c[0]=rows;
    OK(cudaMemset(y,0,512*sizeof(B)));
    lf_mv512<<<dim3(1,32),256>>>(w,x,y,c);
    lf_ingest512<<<1,256>>>(w,x,y+256,c);
    OK(cudaDeviceSynchronize());
    for(int j=0;j<256;j++)CHECK(float(y[j])==float(y[j+256]));
    CHECK(float(y[0])!=0.f);
  }
  OK(cudaMemset(w,0,32768*sizeof(B)));
  OK(cudaMemset(y,0,40960*sizeof(B)));
  OK(cudaDeviceSynchronize());
  c[0]=2;c[1]=2047;c[2]=7;c[3]=2;
  for(int i=0;i<2*32768;i++)x[i]=B(float(i/4096+1));
  lf_tap<<<dim3(16,2),256>>>(x,y+4*4096,c);
  OK(cudaDeviceSynchronize());
  CHECK(float(y[20479])==2.5f&&float(y[40959])==6.5f&&float(y[0])==0);
  for(int i=0;i<128;i++)w[i]=B(1.f);
  lf_remember<<<dim3(8,2),64>>>(x,x+3072,w,ring,c);
  OK(cudaDeviceSynchronize());
  CHECK(float(ring[2048*1024])==2.f&&float(ring[2048*2048-1])==1.f);
  CHECK(fabs(float(ring[0])-cosf(2048.f)+sinf(2048.f))<.01f);
  c[1]=0;
  lf_store<<<dim3(128,2),256>>>(x,x,c);
  lf_mla<<<64,256>>>(w+128,x,y,c);
  OK(cudaDeviceSynchronize());
  CHECK(float(y[0])==5.f&&float(y[16383])==12.f);
  auto logits=buf<float>(154880*2);
  auto ids=buf<int>(32);auto vals=buf<float>(32);
  logits[7]=5.f;logits[154879]=5.f;logits[154881]=42.f;
  lf_best<<<dim3(1,2),256>>>(logits,ids,vals,c);
  OK(cudaDeviceSynchronize());
  CHECK(ids[0]==7&&ids[1]==154879&&ids[16]==1&&vals[16]==42.f);
  auto weights=buf<unsigned char>(3*4194304);
  auto scales=buf<__nv_fp8_e4m3>(3*524288);
  auto mix=buf<float>(8);
  for(int i=0;i<8;i++)ids[i]=0;
  for(int i=0;i<3;i++)mix[i]=0.5f;
  weights[4194304]=0x72;
  scales[524288]=__nv_fp8_e4m3(2.f);
  lf_expert1<<<dim3(256,8),256>>>(weights,scales,mix,ids,x,y);
  OK(cudaDeviceSynchronize());
  CHECK(float(y[0])==7.f&&float(y[7*2048])==7.f&&float(y[1])==0.f);
  for(void*p:{(void*)c,(void*)x,(void*)y,(void*)w,(void*)ring,(void*)logits,
      (void*)ids,(void*)vals,(void*)weights,(void*)scales,(void*)mix})OK(cudaFree(p));
  OK(cudaDeviceReset());
  puts("tap ring-wrap MLA top16 NVFP4 PASS");
}
