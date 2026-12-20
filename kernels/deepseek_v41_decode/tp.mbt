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
