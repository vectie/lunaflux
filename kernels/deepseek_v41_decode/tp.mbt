///|
fn tp() -> String {
  let code =
    $|// One graph-visible rendezvous per stripe. A single CTA publishes only
    $|// after every producer has committed its stores to the NIC-visible page.
    $|struct Pair { uint4* tx; const uint4* rx; volatile unsigned* db; unsigned long long rank; };
    $|__device__ const uint4* exchange_pair(const Pair* p,int count){
    $|  __threadfence_system();__syncthreads();
    $|  volatile unsigned* db=p->db;
    $|  if(!threadIdx.x){
    $|    unsigned seq=db[4]+1;
    $|    db[4]=seq;db[1]=count*16;__threadfence_system();db[0]=seq;
    $|    unsigned long long begin=clock64();
    $|    while(db[2]!=seq){
    $|      if(db[3] || clock64()-begin>30000000000ull) asm volatile("trap;");
    $|      __nanosleep(64);
    $|    }
    $|    if(db[3])asm volatile("trap;");
    $|  }
    $|  __syncthreads();__threadfence_system();
    $|  const uint4* other=p->rx+(db[4]&1)*8192;
    $|  return other;
    $|}
    $|template<int Half, int Slots>
    $|__device__ void stripes(const Pair* p,const int* t,B* data){
    $|  constexpr int width=Half/8;
    $|  int count=t[3]*Slots*width;
    $|  auto q=reinterpret_cast<uint4*>(data);
    $|  int start=p->rank*width;
    $|  FOR(i,count)p->tx[i]=q[i+i/width*width+start];
    $|  const uint4* other=exchange_pair(p,count);
    $|  FOR(i,count)q[i+i/width*width+width-start]=other[i];
    $|}
    $|OP tp_act(const Pair* p,const int* t,B* x){stripes<1152,7>(p,t,x);}
    $|OP tp_eng(const Pair* p,const int* t,B* x){stripes<3072,1>(p,t,x);}
    $|OP f16mv_tp_eng(const B* x,const __half* w,B* y,const Pair* p){
    $|  int m=blockIdx.x*8+threadIdx.x/32;
    $|  x+=blockIdx.y*6144;y+=blockIdx.y*25600+int(p->rank)*12800;
    $|  const uint4* xv=reinterpret_cast<const uint4*>(x);
    $|  const uint4* wv=reinterpret_cast<const uint4*>(w+(long long)m*6144);
    $|  float v=0;
    $|  for(int i=threadIdx.x&31;i<6144/8;i+=32){
    $|    uint4 xb=__ldg(xv+i), wb=__ldg(wv+i);
    $|    const B* xp=reinterpret_cast<const B*>(&xb);
    $|    const __half* wp=reinterpret_cast<const __half*>(&wb);
    $|    #pragma unroll
    $|    for(int q=0;q<8;q++) v=fmaf(float(xp[q]),float(wp[q]),v);
    $|  }
    $|  for(int j=16;j;j>>=1)v+=__shfl_xor_sync(0xffffffff,v,j);
    $|  if(!(threadIdx.x&31))y[m]=B(v);
    $|}
    $|OP tp_eng_out(const Pair* p,const int* t,B* x){
    $|  // 12800 BF16 = 25600 B/row; chunk 4 rows (100 KB <= 128 KB) per exchange.
    $|  constexpr int width=12800/8;
    $|  int start=p->rank*width;
    $|  for(int row=0;row<t[3];row+=4){
    $|    int rows=min(4,t[3]-row);
    $|    int count=rows*width;
    $|    auto q=reinterpret_cast<uint4*>(x+(long long)row*25600);
    $|    FOR(i,count)p->tx[i]=q[i+i/width*width+start];
    $|    const uint4* other=exchange_pair(p,count);
    $|    FOR(i,count)q[i+i/width*width+width-start]=other[i];
    $|    __syncthreads();
    $|  }
    $|}
    $|OP tp_argmax(const Pair* p,const int* t,float* vals,int* ids){
    $|  int rows=(t[3]==8?1:t[3]);
    $|  if(!threadIdx.x){
    $|    float* tx_v=reinterpret_cast<float*>(p->tx);
    $|    int* tx_i=reinterpret_cast<int*>(p->tx+2);
    $|    for(int r=0;r<rows;r++){tx_v[r]=vals[r];tx_i[r]=ids[r];}
    $|  }
    $|  __syncthreads();
    $|  const uint4* other=exchange_pair(p,4);
    $|  if(!threadIdx.x){
    $|    const float* rx_v=reinterpret_cast<const float*>(other);
    $|    const int* rx_i=reinterpret_cast<const int*>(other+2);
    $|    for(int r=0;r<rows;r++){
    $|      float pv=rx_v[r], lv=vals[r];
    $|      int pi=rx_i[r], li=ids[r];
    $|      if(pv>lv||(pv==lv&&pi<li)){vals[r]=pv;ids[r]=pi;}
    $|    }
    $|  }
    $|}
    $|OP tp_out(const Pair* p,const int* t,B* x){stripes<2560,1>(p,t,x);}
    $|// wo_b is row parallel. Reduce FP32 partial products before the
    $|// post transform so there is only one BF16 rounding per output.
    $|OP tp_sum(const Pair* p,const int* t,float* x){
    $|  for(int row=0;row<t[3];row+=4){
    $|    int count=min(4,t[3]-row)*(H/4);
    $|    float* dst=x+row*H;
    $|    FOR(i,count)p->tx[i]=reinterpret_cast<const uint4*>(dst)[i];
    $|    const float* peer=reinterpret_cast<const float*>(exchange_pair(p,count));
    $|    FOR(i,count*4)dst[i]+=peer[i];
    $|    __syncthreads();
    $|  }
    $|}
  code
}
