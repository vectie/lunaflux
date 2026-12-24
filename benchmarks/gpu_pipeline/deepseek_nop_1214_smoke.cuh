// Offline SM75+ tests of the decoder and split-KV reduction only.
#include <cstdio>
#include <cstdlib>
#define OK(c) do { cudaError_t status=(c);if(status!=cudaSuccess){fprintf(stderr,"%d %s\n",__LINE__,cudaGetErrorString(status)); exit(2);} }while(0)
template<int HB>__global__ void test_words(unsigned* mismatches) {
  __shared__ unsigned data[32];
  int lane=threadIdx.x;
  unsigned word=(blockIdx.x*32+lane+17)*0xd168aaadu;
  word=(word^(word>>15))*0xaf723597u;
  data[lane]=word;
  __syncwarp();
  unsigned ref[4],got[4];
  Packet<HB>(data,lane).fragments(ref);
  nop_decode<HB>(lane<4*HB?word:0,lane,got);
  for(int j=0;j<4;j++)if(ref[j]!=got[j])atomicAdd(mismatches,1);
}
template<typename T> T* alloc(unsigned n) {
  T* p=nullptr; OK(cudaMalloc(&p,n*sizeof(T)));return p;
}
int main(){
  int *meta=alloc<int>(24),*sel=alloc<int>(6*512);
  B *x=alloc<B>(6*32768),*kv=alloc<B>(1024*512),*buf=alloc<B>(6*32768),*ref=alloc<B>(6*32768);
  float *sink=alloc<float>(64),*tmp=alloc<float>(8*6*4*2080);
  unsigned *ctr=alloc<unsigned>(1),*ticket=alloc<unsigned>(335),*report=alloc<unsigned>(12);
  Pair *p=alloc<Pair>(1);
  for(unsigned r=0;r<2;r++){
    Pair self={};self.rank=r;
    OK(cudaMemcpy(p,&self,sizeof(Pair),cudaMemcpyHostToDevice));
    nop_seed<<<2048,256>>>(meta,x,kv,sel,sink,ctr,ticket,report,p);
    test_words<5><<<512,32>>>(report);
    test_words<6><<<512,32>>>(report+1);
    attend_nop_chunk<<<dim3(8,6,4),256>>>(meta,x,kv,kv,sink,sel,tmp);
    attend_nop_join<<<dim3(8,6),256>>>(meta,tmp,sink,buf);
    attend_decode_quad<<<dim3(8,6),256>>>(meta,x,kv,kv,sink,sel,ref);
    nop_attn_check<<<384,256>>>(ref,buf,report,p);
    OK(cudaGetLastError());OK(cudaDeviceSynchronize());
    unsigned m[12];float err[3];
    OK(cudaMemcpy(m,report,sizeof(m),cudaMemcpyDeviceToHost));
    OK(cudaMemcpy(err,report+8,sizeof(err),cudaMemcpyDeviceToHost));
    float rel=sqrtf(err[1]/err[2]);
    printf("%u HB5=%u HB6=%u peak=%g rel=%g nf=%u\n",r,m[0],m[1],err[0],rel,m[11]);
    if(m[0]||m[1]||m[11]||!(rel<.005f))return 1;
  }
  OK(cudaFree(meta));OK(cudaFree(sel));OK(cudaFree(x));OK(cudaFree(kv));OK(cudaFree(buf));OK(cudaFree(ref));OK(cudaFree(sink));OK(cudaFree(tmp));OK(cudaFree(ctr));OK(cudaFree(ticket));OK(cudaFree(report));OK(cudaFree(p));
}
