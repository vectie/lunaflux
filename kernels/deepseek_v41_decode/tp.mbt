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
    $|template<int Half, int Slots, int StepRows=8>
    $|__device__ void stripes(const Pair* p,const int* t,B* data){
    $|  constexpr int width=Half/8;
    $|  int start=p->rank*width;
    $|  for(int row=0;row<t[3];row+=StepRows){
    $|    int rows=min(StepRows,t[3]-row);
    $|    int count=rows*Slots*width;
    $|    auto q=reinterpret_cast<uint4*>(data+(long long)row*Slots*Half*2);
    $|    FOR(i,count)p->tx[i]=q[i+i/width*width+start];
    $|    const uint4* other=exchange_pair(p,count);
    $|    FOR(i,count)q[i+i/width*width+width-start]=other[i];
    $|    __syncthreads();
    $|  }
    $|}
    $|OP tp_act(const Pair* p,const int* t,B* x){stripes<1152,7,8>(p,t,x);}
    $|OP tp_eng(const Pair* p,const int* t,B* x){stripes<3072,1,16>(p,t,x);}
    $|OP f16mv_tp_eng(const B* x,const __half* w,B* y,const Pair* p,const int* tok){
    $|  int total_rows=tok[3];
    $|  int m=blockIdx.x*8+threadIdx.x/32;
    $|  int shift=int(p->rank)*12800;
    $|  const uint4* wv=reinterpret_cast<const uint4*>(w+(long long)m*6144);
    $|  for(int base=0;base<total_rows;base+=8){
    $|    int rows=min(8,total_rows-base);
    $|    float v0=0.f,v1=0.f,v2=0.f,v3=0.f,v4=0.f,v5=0.f,v6=0.f,v7=0.f;
    $|    for(int i=threadIdx.x&31;i<6144/8;i+=32){
    $|      uint4 wb=__ldg(wv+i);
    $|      const __half* wp=reinterpret_cast<const __half*>(&wb);
    $|      float wf[8];
    $|      #pragma unroll
    $|      for(int q=0;q<8;q++)wf[q]=float(wp[q]);
    $|      auto acc=[&](int r,float& v){
    $|        uint4 xb=__ldg(reinterpret_cast<const uint4*>(x+(long long)(base+r)*6144)+i);
    $|        const B* xp=reinterpret_cast<const B*>(&xb);
    $|        #pragma unroll
    $|        for(int q=0;q<8;q++)v=fmaf(float(xp[q]),wf[q],v);
    $|      };
    $|      acc(0,v0);
    $|      if(rows>1)acc(1,v1);if(rows>2)acc(2,v2);if(rows>3)acc(3,v3);
    $|      if(rows>4)acc(4,v4);if(rows>5)acc(5,v5);if(rows>6)acc(6,v6);if(rows>7)acc(7,v7);
    $|    }
    $|    auto put=[&](int r,float v){
    $|      for(int j=16;j;j>>=1)v+=__shfl_xor_sync(0xffffffff,v,j);
    $|      if(!(threadIdx.x&31))y[(long long)(base+r)*25600+shift+m]=B(v);
    $|    };
    $|    put(0,v0);
    $|    if(rows>1)put(1,v1);if(rows>2)put(2,v2);if(rows>3)put(3,v3);
    $|    if(rows>4)put(4,v4);if(rows>5)put(5,v5);if(rows>6)put(6,v6);if(rows>7)put(7,v7);
    $|  }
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
    $|  int rows=(t[3]>6?1:t[3]);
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
    $|OP tp_out(const Pair* p,const int* t,B* x){stripes<2560,1,16>(p,t,x);}
    $|// wo_b is row parallel. Reduce FP32 partial products before the
    $|// post transform so there is only one BF16 rounding per output.
    $|OP tp_sum(const Pair* p,const int* t,float* x){
    $|  // A complete six-row verification fits in one 128 KiB RX slot.
    $|  constexpr int stripe=8192/(H/4);
    $|  for(int row=0;row<t[3];row+=stripe){
    $|    int count=min(stripe,t[3]-row)*(H/4);
    $|    float* dst=x+row*H;
    $|    FOR(i,count)p->tx[i]=reinterpret_cast<const uint4*>(dst)[i];
    $|    const float4* peer=reinterpret_cast<const float4*>(exchange_pair(p,count));
    $|    float4* dst4=reinterpret_cast<float4*>(dst);
    $|    FOR(i,count){
    $|      float4 a=dst4[i], b=peer[i];
    $|      dst4[i]=make_float4(a.x+b.x,a.y+b.y,a.z+b.z,a.w+b.w);
    $|    }
    $|    __syncthreads();
    $|  }
    $|}
  code
}
