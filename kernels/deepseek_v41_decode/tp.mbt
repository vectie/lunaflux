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
    $|  const uint4* other=p->rx+(db[4]&1)*524288;
    $|  return other;
    $|}
    $|// The launch height is the exact live extent, including a partial
    $|// tail after full stripes. Only CTA zero may advance the doorbell.
    $|// Resolve the RX slot once, after the NIC acknowledgement. Reading
    $|// volatile db[4] from each residual lane emits a system-scope load.
    $|OP tp_publish_bf16(const Pair* p,const uint4** received){
    $|  if(blockIdx.y)return;
    $|  const uint4* slot=exchange_pair(p,gridDim.y*(H/8));
    $|  if(!threadIdx.x)*received=slot;
    $|}
    $|// Multi-CTA FP32 decode reduction publisher + saved-slot adder (no per-channel LD.E.STRONG.SYS).
    $|OP tp_publish_f32(const Pair* p,const uint4** received){
    $|  if(blockIdx.y)return;
    $|  const uint4* slot=exchange_pair(p,gridDim.y*(H/4));
    $|  if(!threadIdx.x)*received=slot;
    $|}
    $|OP tp_sum_dec_add(const uint4* const* received,float* x){
    $|  int row=blockIdx.y, col=blockIdx.x*128+threadIdx.x;
    $|  const float4* peer=reinterpret_cast<const float4*>(*received)+(long long)row*(H/4);
    $|  float4* dst=reinterpret_cast<float4*>(x+(long long)row*H);
    $|  float4 a=dst[col], b=peer[col];
    $|  dst[col]=make_float4(a.x+b.x,a.y+b.y,a.z+b.z,a.w+b.w);
    $|}
    $|__device__ __forceinline__ float peer_bf16(const uint4* const* received,int j){
    $|  return float(reinterpret_cast<const B*>(*received)[j]);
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
    $|OP tp_act(const Pair* p,const int* t,B* x){stripes<1152,7,128>(p,t,x);}
    $|OP tp_eng(const Pair* p,const int* t,B* x){stripes<3072,1,256>(p,t,x);}
    $|// Pack/receive have one CTA per row. The middle kernel obtains the
    $|// exact tail extent from the same launch height, with a single publisher.
    $|template<int Width,bool Receive>
    $|__device__ __forceinline__ void eng_copy(const Pair* p,uint4* x){
    $|  int row=blockIdx.y, side=int(p->rank)^int(Receive);
    $|  x+=(2*row+side)*Width;
    $|  if constexpr(Receive){
    $|    const uint4* src=p->rx+(p->db[4]&1)*524288+row*Width;
    $|    FOR(i,Width)x[i]=src[i];
    $|  }else{
    $|    uint4* dst=p->tx+row*Width;
    $|    FOR(i,Width)dst[i]=x[i];
    $|  }
    $|}
    $|OP tp_eng_pack(const Pair* p,uint4* x){eng_copy<384,false>(p,x);}
    $|OP tp_eng_exchange(const Pair* p){if(!blockIdx.y)exchange_pair(p,gridDim.y*384);}
    $|OP tp_eng_receive(const Pair* p,uint4* x){eng_copy<384,true>(p,x);}
    $|OP tp_eng_out_pack(const Pair* p,uint4* x){eng_copy<1600,false>(p,x);}
    $|OP tp_eng_out_exchange(const Pair* p){if(!blockIdx.y)exchange_pair(p,gridDim.y*1600);}
    $|OP tp_eng_out_receive(const Pair* p,uint4* x){eng_copy<1600,true>(p,x);}
    $|OP f16mv_tp_eng(const B* x,const __half* w,B* y,const Pair* p,const int* tok){
    $|  int total_rows=tok[3];
    $|  int m=blockIdx.x*8+threadIdx.x/32;
    $|  int lane=threadIdx.x&31;
    $|  int shift=int(p->rank)*12800;
    $|  const uint4* wv=reinterpret_cast<const uint4*>(w+(long long)m*6144);
    $|  unsigned long long cold, hot;
    $|  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;":"=l"(cold));
    $|  asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;":"=l"(hot));
    $|  auto ld_w=[&](int idx){
    $|    uint4 v;
    $|    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3},[%4],%5;"
    $|      :"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"l"(wv+idx),"l"(cold));
    $|    return v;
    $|  };
    $|  auto ld_x=[&](int r,int idx){
    $|    uint4 v;
    $|    asm volatile("ld.global.L2::cache_hint.v4.u32 {%0,%1,%2,%3},[%4],%5;"
    $|      :"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"l"(reinterpret_cast<const uint4*>(x+(long long)r*6144)+idx),"l"(hot));
    $|    return v;
    $|  };
    $|  for(int base=0;base<total_rows;base+=16){
    $|    int rows=min(16,total_rows-base);
    $|    float v[16]={};
    $|    uint4 w_cur=ld_w(lane);
    $|    #pragma unroll 1
    $|    for(int i=lane;i<6144/8;i+=32){
    $|      uint4 w_nxt;
    $|      if(i+32<6144/8)w_nxt=ld_w(i+32);
    $|      const __half* wp=reinterpret_cast<const __half*>(&w_cur);
    $|      float wf[8];
    $|      #pragma unroll
    $|      for(int q=0;q<8;q++)wf[q]=float(wp[q]);
    $|      for(int r=0;r<rows;r++){
    $|        uint4 xb=ld_x(base+r,i);
    $|        const B* xp=reinterpret_cast<const B*>(&xb);
    $|        float acc=v[r];
    $|        #pragma unroll
    $|        for(int q=0;q<8;q++)acc=fmaf(float(xp[q]),wf[q],acc);
    $|        v[r]=acc;
    $|      }
    $|      w_cur=w_nxt;
    $|    }
    $|    for(int r=0;r<rows;r++){
    $|      float val=v[r];
    $|      for(int j=16;j;j>>=1)val+=__shfl_xor_sync(0xffffffff,val,j);
    $|      if(!lane)y[(long long)(base+r)*25600+shift+m]=B(val);
    $|    }
    $|  }
    $|}
    $|OP tp_eng_out(const Pair* p,const int* t,B* x){
    $|  // 12800 BF16 = 25600 B/row; chunk 80 rows (2.00 MB <= 2 MiB) per exchange.
    $|  constexpr int width=12800/8;
    $|  int start=p->rank*width;
    $|  for(int row=0;row<t[3];row+=80){
    $|    int rows=min(80,t[3]-row);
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
    $|OP tp_out(const Pair* p,const int* t,B* x){stripes<2560,1,256>(p,t,x);}
    $|// Multi-CTA parallel pack + 1-CTA RoCE exchange + multi-CTA add for wide prefill stripes (102 rows/stripe).
    $|template<int S>
    $|__device__ __forceinline__ void tp_sum_pack_impl(const Pair* p,const int* t,const float* x){
    $|  int row=S*102+blockIdx.y;
    $|  if(row>=t[3])return;
    $|  int col=blockIdx.x*128+threadIdx.x;
    $|  p->tx[(long long)blockIdx.y*(H/4)+col]=reinterpret_cast<const uint4*>(x+(long long)row*H)[col];
    $|}
    $|template<int S>
    $|__device__ __forceinline__ void tp_sum_xchg_impl(const Pair* p,const int* t){
    $|  int rows=min(102,t[3]-S*102);
    $|  if(rows<=0)return;
    $|  exchange_pair(p,rows*(H/4));
    $|}
    $|template<int S>
    $|__device__ __forceinline__ void tp_sum_add_impl(const Pair* p,const int* t,float* x){
    $|  int row=S*102+blockIdx.y;
    $|  if(row>=t[3])return;
    $|  int col=blockIdx.x*128+threadIdx.x;
    $|  const float4* peer=reinterpret_cast<const float4*>(p->rx+(p->db[4]&1)*524288)+(long long)blockIdx.y*(H/4);
    $|  float4* dst=reinterpret_cast<float4*>(x+(long long)row*H);
    $|  float4 a=dst[col], b=peer[col];
    $|  dst[col]=make_float4(a.x+b.x,a.y+b.y,a.z+b.z,a.w+b.w);
    $|}
    $|OP tp_sum_pack_0(const Pair* p,const int* t,const float* x){tp_sum_pack_impl<0>(p,t,x);}
    $|OP tp_sum_pack_1(const Pair* p,const int* t,const float* x){tp_sum_pack_impl<1>(p,t,x);}
    $|OP tp_sum_pack_2(const Pair* p,const int* t,const float* x){tp_sum_pack_impl<2>(p,t,x);}
    $|OP tp_sum_pack_3(const Pair* p,const int* t,const float* x){tp_sum_pack_impl<3>(p,t,x);}
    $|OP tp_sum_pack_4(const Pair* p,const int* t,const float* x){tp_sum_pack_impl<4>(p,t,x);}
    $|OP tp_sum_pack_5(const Pair* p,const int* t,const float* x){tp_sum_pack_impl<5>(p,t,x);}
    $|OP tp_sum_xchg_0(const Pair* p,const int* t){tp_sum_xchg_impl<0>(p,t);}
    $|OP tp_sum_xchg_1(const Pair* p,const int* t){tp_sum_xchg_impl<1>(p,t);}
    $|OP tp_sum_xchg_2(const Pair* p,const int* t){tp_sum_xchg_impl<2>(p,t);}
    $|OP tp_sum_xchg_3(const Pair* p,const int* t){tp_sum_xchg_impl<3>(p,t);}
    $|OP tp_sum_xchg_4(const Pair* p,const int* t){tp_sum_xchg_impl<4>(p,t);}
    $|OP tp_sum_xchg_5(const Pair* p,const int* t){tp_sum_xchg_impl<5>(p,t);}
    $|OP tp_sum_add_0(const Pair* p,const int* t,float* x){tp_sum_add_impl<0>(p,t,x);}
    $|OP tp_sum_add_1(const Pair* p,const int* t,float* x){tp_sum_add_impl<1>(p,t,x);}
    $|OP tp_sum_add_2(const Pair* p,const int* t,float* x){tp_sum_add_impl<2>(p,t,x);}
    $|OP tp_sum_add_3(const Pair* p,const int* t,float* x){tp_sum_add_impl<3>(p,t,x);}
    $|OP tp_sum_add_4(const Pair* p,const int* t,float* x){tp_sum_add_impl<4>(p,t,x);}
    $|OP tp_sum_add_5(const Pair* p,const int* t,float* x){tp_sum_add_impl<5>(p,t,x);}
    $|// Multi-CTA BF16-wire prefill tp_sum (512 rows/stripe in 8 MiB RX slot = 1 RoCE round-trip per 512 rows!).
    $|template<int S>
    $|__device__ __forceinline__ void tp_sum_bf16_pack_impl(const Pair* p,const int* t,const float* x){
    $|  int row=S*512+blockIdx.y;
    $|  if(row>=t[3])return;
    $|  int col=blockIdx.x*128+threadIdx.x; // 0..639 (uint4 of 8 BF16s)
    $|  const float4* a=reinterpret_cast<const float4*>(x+(long long)row*H)+col*2;
    $|  float4 f0=a[0], f1=a[1];
    $|  uint4 pack;
    $|  B* dst=reinterpret_cast<B*>(&pack);
    $|  dst[0]=B(f0.x);dst[1]=B(f0.y);dst[2]=B(f0.z);dst[3]=B(f0.w);
    $|  dst[4]=B(f1.x);dst[5]=B(f1.y);dst[6]=B(f1.z);dst[7]=B(f1.w);
    $|  p->tx[(long long)blockIdx.y*(H/8)+col]=pack;
    $|}
    $|template<int S>
    $|__device__ __forceinline__ void tp_sum_bf16_xchg_impl(const Pair* p,const int* t){
    $|  int rows=min(512,t[3]-S*512);
    $|  if(rows<=0)return;
    $|  exchange_pair(p,rows*(H/8));
    $|}
    $|template<int S>
    $|__device__ __forceinline__ void tp_sum_bf16_add_impl(const Pair* p,const int* t,float* x){
    $|  int row=S*512+blockIdx.y;
    $|  if(row>=t[3])return;
    $|  int col=blockIdx.x*128+threadIdx.x;
    $|  uint4 pk=p->rx[(p->db[4]&1)*524288+(long long)blockIdx.y*(H/8)+col];
    $|  const B* pb=reinterpret_cast<const B*>(&pk);
    $|  float4* dst=reinterpret_cast<float4*>(x+(long long)row*H)+col*2;
    $|  float4 a0=dst[0], a1=dst[1];
    $|  dst[0]=make_float4(float(B(a0.x))+float(pb[0]),float(B(a0.y))+float(pb[1]),float(B(a0.z))+float(pb[2]),float(B(a0.w))+float(pb[3]));
    $|  dst[1]=make_float4(float(B(a1.x))+float(pb[4]),float(B(a1.y))+float(pb[5]),float(B(a1.z))+float(pb[6]),float(B(a1.w))+float(pb[7]));
    $|}
    $|OP tp_sum_bf16_pack_0(const Pair* p,const int* t,const float* x){tp_sum_bf16_pack_impl<0>(p,t,x);}
    $|OP tp_sum_bf16_pack_1(const Pair* p,const int* t,const float* x){tp_sum_bf16_pack_impl<1>(p,t,x);}
    $|OP tp_sum_bf16_pack_2(const Pair* p,const int* t,const float* x){tp_sum_bf16_pack_impl<2>(p,t,x);}
    $|OP tp_sum_bf16_xchg_0(const Pair* p,const int* t){tp_sum_bf16_xchg_impl<0>(p,t);}
    $|OP tp_sum_bf16_xchg_1(const Pair* p,const int* t){tp_sum_bf16_xchg_impl<1>(p,t);}
    $|OP tp_sum_bf16_xchg_2(const Pair* p,const int* t){tp_sum_bf16_xchg_impl<2>(p,t);}
    $|OP tp_sum_bf16_add_0(const Pair* p,const int* t,float* x){tp_sum_bf16_add_impl<0>(p,t,x);}
    $|OP tp_sum_bf16_add_1(const Pair* p,const int* t,float* x){tp_sum_bf16_add_impl<1>(p,t,x);}
    $|OP tp_sum_bf16_add_2(const Pair* p,const int* t,float* x){tp_sum_bf16_add_impl<2>(p,t,x);}
    $|// BF16-wire MoE sum reduction: halves RoCE payload & pinned-memory copy (60 KB vs 120 KB for 6 rows).
    $|OP tp_sum_bf16(const Pair* p,const int* t,float* x){
    $|  int rows=t[3];
    $|  int count=rows*(H/8); // uint4s of BF16 (8 BF16s = 16 B)
    $|  FOR(i,count){
    $|    const float4* a=reinterpret_cast<const float4*>(x)+i*2;
    $|    float4 f0=a[0], f1=a[1];
    $|    uint4 pack;
    $|    B* dst=reinterpret_cast<B*>(&pack);
    $|    dst[0]=B(f0.x);dst[1]=B(f0.y);dst[2]=B(f0.z);dst[3]=B(f0.w);
    $|    dst[4]=B(f1.x);dst[5]=B(f1.y);dst[6]=B(f1.z);dst[7]=B(f1.w);
    $|    p->tx[i]=pack;
    $|  }
    $|  const uint4* peer=exchange_pair(p,count);
    $|  FOR(i,count){
    $|    uint4 pk=peer[i];
    $|    const B* pb=reinterpret_cast<const B*>(&pk);
    $|    float4* dst=reinterpret_cast<float4*>(x)+i*2;
    $|    float4 a0=dst[0], a1=dst[1];
    $|    dst[0]=make_float4(float(B(a0.x))+float(pb[0]),float(B(a0.y))+float(pb[1]),float(B(a0.z))+float(pb[2]),float(B(a0.w))+float(pb[3]));
    $|    dst[1]=make_float4(float(B(a1.x))+float(pb[4]),float(B(a1.y))+float(pb[5]),float(B(a1.z))+float(pb[6]),float(B(a1.w))+float(pb[7]));
    $|  }
    $|}
    $|// wo_b is row parallel. Reduce FP32 partial products before the
    $|// post transform so there is only one BF16 rounding per output.
    $|OP tp_sum(const Pair* p,const int* t,float* x){
    $|  // 102 FP32 rows (2,088,960 B <= 2 MiB) fit in one RX slot.
    $|  constexpr int stripe=524288/(H/4);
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
