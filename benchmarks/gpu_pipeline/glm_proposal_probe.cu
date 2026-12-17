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
  auto c=buf<int>(37);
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
  c[0]=2;c[1]=2045;c[36]=0;logits[9]=logits[101010]=25.f;
  auto winners=buf<int>(256);
  lf_mtp_blocks<<<256,256>>>(logits,winners);
  lf_mtp_next<<<1,256>>>(logits,winners,ids,c);
  OK(cudaDeviceSynchronize());
  CHECK(ids[0]==9&&c[1]==2047&&c[0]==1&&c[4]==9&&c[36]==1);
  logits[154879]=26.f;
  lf_mtp_blocks<<<256,256>>>(logits,winners);
  lf_mtp_next<<<1,256>>>(logits,winners,ids,c);
  OK(cudaDeviceSynchronize());
  CHECK(ids[0]==9&&ids[1]==154879&&c[1]==2048&&c[36]==2);
  OK(cudaFree(winners));
  auto weights=buf<unsigned char>(3*4194304);
  auto scales=buf<__nv_fp8_e4m3>(3*524288);
  auto mix=buf<float>(8);
  auto bias=buf<float>(288);
  bias[287]=1.f;
  lf_route<<<1,256>>>(w+256,bias,ids,mix);
  OK(cudaDeviceSynchronize());
  CHECK(ids[0]==287);
  for(int i=0;i<8;i++)CHECK((!i||ids[i]==i-1)&&mix[i]==.3125f);
  OK(cudaFree(bias));
  for(int i=0;i<8;i++)ids[i]=0;
  for(int i=0;i<3;i++)mix[i]=0.5f;
  weights[4194304]=0x72;
  scales[524288]=__nv_fp8_e4m3(2.f);
  lf_expert1<<<dim3(256,8),256>>>(weights,scales,mix,ids,x,y);
  OK(cudaDeviceSynchronize());
  CHECK(float(y[0])==7.f&&float(y[7*2048])==7.f&&float(y[1])==0.f);
  weights[8388608]=0x32;scales[1048576]=__nv_fp8_e4m3(1.f);
  lf_expert2<<<dim3(256,8),256>>>(weights,scales,mix,ids,x,y+16384);
  lf_gate<<<dim3(8,8),256>>>(y,y+16384);
  lf_expert_gate_up<<<dim3(256,8),256>>>(weights,scales,mix,ids,x,y+16384);
  OK(cudaDeviceSynchronize());
  for(int i=0;i<16384;i++)CHECK(float(y[i])==float(y[i+16384]));
  for(void*p:{(void*)c,(void*)x,(void*)y,(void*)w,(void*)ring,(void*)logits,
      (void*)ids,(void*)vals,(void*)weights,(void*)scales,(void*)mix})OK(cudaFree(p));
  OK(cudaDeviceReset());
  puts("tap ring-wrap MLA top16 NVFP4 PASS");
}
