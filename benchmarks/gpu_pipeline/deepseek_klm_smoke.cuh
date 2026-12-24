// Isolated device checks with pre-filled peer replies, no live transport.
// Compile against the indicated production primitives and M kernels only.
#include <stdio.h>
#include <assert.h>
#define OK(x) do{auto e=(x);if(e!=cudaSuccess){fprintf(stderr,"%s\n",cudaGetErrorString(e));exit(1);}}while(0)
template<class T>T* alloc(int n){
  T* p=nullptr;
  OK(cudaMallocManaged(&p,n*sizeof(T)));OK(cudaMemset(p,0,n*sizeof(T)));
  return p;
}
int main(){
  auto w=alloc<uint4>(64640*32), rows=alloc<uint4>(64640*32);
  auto ids=alloc<int>(4*505),mtp=alloc<int>(16);
  auto scores=alloc<B>(505),y=alloc<B>(64640*5),w1=alloc<B>(129280*256);
  auto p=alloc<Pair>(1);auto tx=alloc<uint4>(1);auto rx=alloc<uint4>(524289);
  auto db=alloc<unsigned>(5);OK(cudaDeviceSynchronize());
  p->tx=tx;p->rx=rx;p->db=db;
  for(int j=0;j<64640;j++) for(int q=0;q<32;q++){
    auto a=w+(j/32)*1024+q*32+j%32;
    for(int i=0;i<8;i++)reinterpret_cast<__half*>(a)[i]=__float2half(float(j%8)/256.f);
  }
  for(int i=0;i<256;i++)w1[129279*256+i]=B(1.f);
  // Test ties, empty tail lanes, last segment, and last global token.
  for(int j=0;j<505;j++)for(int r=1;r<=4;r++){
    y[r*64640+j*128+127]=B(j==504?10.f:1.f);
    if(j==0)y[r*64640+7]=B(1.f);
  }
  klm_rows<<<8080,256>>>(w,rows);
  klm_nominate<<<dim3(64,4),256>>>(y,ids);
  OK(cudaDeviceSynchronize());
  for(int r=0;r<4;r++)for(int j=0;j<505;j++)assert(ids[r*505+j]==(j?j*128+127:7));
  for(int rank=0;rank<2;rank++){
    p->rank=rank;
    mtp[1]=129279;
    db[2]=rank+1;
    rx[((rank+1)&1)*524288]=make_uint4(0,0,0x3f800000,0);
    klm_tail_1<<<64,256>>>(mtp,w1,rows,y,ids,scores);
    klm_pick_1<<<1,256>>>(p,scores,ids,mtp);
    OK(cudaDeviceSynchronize());
    for(int j=0;j<505;j++)assert(float(scores[j])==(j==504?17.f:8.f));
    assert(mtp[2]==rank*64640+64639);
    float confidence;
    memcpy(&confidence,mtp+7,sizeof(float));
    assert(fabsf(confidence-1.f/(1.f+504.f*expf(-9.f)+expf(-17.f)))<1e-5f);
  }
  void* all[]={db,rx,tx,p,w1,y,scores,mtp,ids,rows,w};
  for(void* ptr:all)OK(cudaFree(ptr));
  puts("PASS compact drafts, 505 columns, both ranks, ties and boundary ids");
}
