///|
/// Pure MoonBit AOT CUDA codegen for Blackwell (`sm_121a`) Tensor Core
/// `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` EXL3 dequant-into-registers.
///
/// Uses 2-stage `cp.async.cg.shared.global` cross-iteration software pipelining
/// (overlapping LPDDR5X fetch of K-tile `i+16` with `dp4a` + `mma.sync` on K-tile `i`)
/// and `__shared__` job metadata (`STACK:0`).
fn mma() -> String {
  let code =
    $|__device__ __forceinline__ void cp_async_16(void* sm_ptr,const void* g_ptr){
    $|  unsigned sm_addr=static_cast<unsigned>(__cvta_generic_to_shared(sm_ptr));
    $|  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sm_addr), "l"(g_ptr));
    $|}
    $|template<int HB,int R,bool Partial=false>
    $|__device__ __forceinline__ void dot_mma(
    $|    const unsigned* __restrict__ tr,const float* __restrict__ hx,
    $|    const __half* sv,B* y,int k,int n,int stride,int offset=0,int full=0,int width=H){
    $|  constexpr int words=HB*4;
    $|  const int warp=threadIdx.x>>5, wtid=threadIdx.x&31;
    $|  const int gid=wtid>>2, tig=wtid&3;
    $|  __shared__ alignas(16) unsigned sm_tile[4][2][2][words];
    $|  __shared__ float out_s[R][128];
    $|  __shared__ float tmp[128];
    $|  float d[2][4]={};
    $|  const int base_tile=blockIdx.x*8+offset/16+warp*2;
    $|  const int nt=n/16;
    $|  const float* hxr=(gid<R)?(hx+(long long)gid*stride*k):nullptr;
    $|  if(k>0 && wtid<HB){
    $|    const unsigned* t0=tr+(long long)base_tile*words;
    $|    if(base_tile<nt)cp_async_16(reinterpret_cast<uint4*>(sm_tile[warp][0][0])+wtid,reinterpret_cast<const uint4*>(t0)+wtid);
    $|    if(base_tile+1<nt)cp_async_16(reinterpret_cast<uint4*>(sm_tile[warp][0][1])+wtid,reinterpret_cast<const uint4*>(t0+words)+wtid);
    $|  }
    $|  asm volatile("cp.async.commit_group;");
    $|  for(int i=0;i<k;i+=16){
    $|    int st=(i>>4)&1, nxt=st^1;
    $|    if(i+16<k){
    $|      if(wtid<HB){
    $|        const unsigned* tn=tr+((long long)((i+16)>>4)*nt+base_tile)*words;
    $|        if(base_tile<nt)cp_async_16(reinterpret_cast<uint4*>(sm_tile[warp][nxt][0])+wtid,reinterpret_cast<const uint4*>(tn)+wtid);
    $|        if(base_tile+1<nt)cp_async_16(reinterpret_cast<uint4*>(sm_tile[warp][nxt][1])+wtid,reinterpret_cast<const uint4*>(tn+words)+wtid);
    $|      }
    $|      asm volatile("cp.async.commit_group;");
    $|      asm volatile("cp.async.wait_group 1;");
    $|    }else{
    $|      asm volatile("cp.async.wait_group 0;");
    $|    }
    $|    __syncwarp();
    $|    unsigned b0=0u, b1=0u;
    $|    if(hxr){
    $|      __half2 h0=__float22half2_rn(make_float2(__ldg(hxr+i+2*tig),__ldg(hxr+i+2*tig+1)));
    $|      __half2 h1=__float22half2_rn(make_float2(__ldg(hxr+i+2*tig+8),__ldg(hxr+i+2*tig+9)));
    $|      b0=*reinterpret_cast<unsigned*>(&h0);
    $|      b1=*reinterpret_cast<unsigned*>(&h1);
    $|    }
    $|    #pragma unroll
    $|    for(int ti=0;ti<2;ti++){
    $|      if(base_tile+ti>=nt)continue;
    $|      const unsigned* ts=sm_tile[warp][st][ti];
    $|      int base_bit=gid*HB*16+16;
    $|      float w[8];
    $|      #pragma unroll
    $|      for(int q=0;q<8;q++){
    $|        int p=tig*8+q;
    $|        int ab=base_bit+(((p+1)*HB)>>1);
    $|        int aw=ab>>5;
    $|        unsigned lo=ts[aw?aw-1:words-1];
    $|        unsigned hi=(aw<words)?ts[aw]:0u;
    $|        unsigned stw=__funnelshift_l(hi,lo,ab&31)>>16;
    $|        unsigned z=stw*0x83DCD12Du, h;
    $|        asm("dp4a.u32.u32 %0, %1, 0x01010101, 1024;" : "=r"(h) : "r"(z));
    $|        w[q]=fmaf((float)h,0.00676727294921875f,-10.3828125f);
    $|      }
    $|      __half2 ha0=__float22half2_rn(make_float2(w[0],w[1]));
    $|      __half2 ha1=__float22half2_rn(make_float2(w[4],w[5]));
    $|      __half2 ha2=__float22half2_rn(make_float2(w[2],w[3]));
    $|      __half2 ha3=__float22half2_rn(make_float2(w[6],w[7]));
    $|      unsigned a0=*reinterpret_cast<unsigned*>(&ha0);
    $|      unsigned a1=*reinterpret_cast<unsigned*>(&ha1);
    $|      unsigned a2=*reinterpret_cast<unsigned*>(&ha2);
    $|      unsigned a3=*reinterpret_cast<unsigned*>(&ha3);
    $|      asm volatile(
    $|        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
    $|        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
    $|        : "+f"(d[ti][0]), "+f"(d[ti][1]), "+f"(d[ti][2]), "+f"(d[ti][3])
    $|        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    $|    }
    $|  }
    $|  int r0=2*tig, r1=r0+1;
    $|  #pragma unroll
    $|  for(int ti=0;ti<2;ti++){
    $|    int c0=(warp*2+ti)*16+gid;
    $|    if(r0<R){out_s[r0][c0]=d[ti][0];out_s[r0][c0+8]=d[ti][2];}
    $|    if(r1<R){out_s[r1][c0]=d[ti][1];out_s[r1][c0+8]=d[ti][3];}
    $|  }
    $|  __syncthreads();
    $|  #pragma unroll
    $|  for(int r=0;r<R;r++){
    $|    int c=blockIdx.x*128+threadIdx.x;
    $|    if constexpr(Partial){
    $|      if(c<width)reinterpret_cast<float*>(y)[(long long)r*(full?full:width)+c]=out_s[r][threadIdx.x];
    $|    }else{
    $|      if(c+offset<n){
    $|        float v=wht(out_s[r][threadIdx.x],tmp);
    $|        y[(long long)r*stride*(full?full:n)+c]=B((v*(1.f/128.f))*float(__ldg(sv+c)));
    $|      }
    $|    }
    $|  }
    $|}
    $|// Tensor Core grouped MoE dot product for 1..8 active rows (cp.async 2-stage pipeline + STACK:0).
    $|template<int HB,bool Partial=false>
    $|__device__ __forceinline__ void dot_mma_grouped(
    $|    const unsigned* __restrict__ tr,const float* __restrict__ hx,
    $|    const __half* sv,B* y,float* pbuf,int k_full,int ks,int k,int n,int full,int shift,int os,int part,
    $|    int cnt,const int* s_ri,const int* s_ds,const int* s_hs){
    $|  constexpr int words=HB*4;
    $|  const int warp=threadIdx.x>>5, wtid=threadIdx.x&31;
    $|  const int gid=wtid>>2, tig=wtid&3;
    $|  __shared__ alignas(16) unsigned sm_tile[4][2][2][words];
    $|  __shared__ float out_s[8][128];
    $|  __shared__ float tmp[128];
    $|  float d[2][4]={};
    $|  const int base_tile=blockIdx.x*8+warp*2;
    $|  const int nt=n/16;
    $|  const float* hxp=(gid<cnt)?(hx+(long long)s_hs[gid]*k_full+ks):nullptr;
    $|  if(k>0 && wtid<HB){
    $|    const unsigned* t0=tr+(long long)base_tile*words;
    $|    cp_async_16(reinterpret_cast<uint4*>(sm_tile[warp][0][0])+wtid,reinterpret_cast<const uint4*>(t0)+wtid);
    $|    cp_async_16(reinterpret_cast<uint4*>(sm_tile[warp][0][1])+wtid,reinterpret_cast<const uint4*>(t0+words)+wtid);
    $|  }
    $|  asm volatile("cp.async.commit_group;");
    $|  for(int i=0;i<k;i+=16){
    $|    int st=(i>>4)&1, nxt=st^1;
    $|    if(i+16<k){
    $|      if(wtid<HB){
    $|        const unsigned* tn=tr+((long long)((i+16)>>4)*nt+base_tile)*words;
    $|        cp_async_16(reinterpret_cast<uint4*>(sm_tile[warp][nxt][0])+wtid,reinterpret_cast<const uint4*>(tn)+wtid);
    $|        cp_async_16(reinterpret_cast<uint4*>(sm_tile[warp][nxt][1])+wtid,reinterpret_cast<const uint4*>(tn+words)+wtid);
    $|      }
    $|      asm volatile("cp.async.commit_group;");
    $|      asm volatile("cp.async.wait_group 1;");
    $|    }else{
    $|      asm volatile("cp.async.wait_group 0;");
    $|    }
    $|    __syncwarp();
    $|    unsigned b0=0u, b1=0u;
    $|    if(hxp){
    $|      __half2 h0=__float22half2_rn(make_float2(__ldg(hxp+i+2*tig),__ldg(hxp+i+2*tig+1)));
    $|      __half2 h1=__float22half2_rn(make_float2(__ldg(hxp+i+2*tig+8),__ldg(hxp+i+2*tig+9)));
    $|      b0=*reinterpret_cast<unsigned*>(&h0);
    $|      b1=*reinterpret_cast<unsigned*>(&h1);
    $|    }
    $|    #pragma unroll
    $|    for(int ti=0;ti<2;ti++){
    $|      const unsigned* ts=sm_tile[warp][st][ti];
    $|      int base_bit=gid*HB*16+16;
    $|      float w[8];
    $|      #pragma unroll
    $|      for(int q=0;q<8;q++){
    $|        int p=tig*8+q;
    $|        int ab=base_bit+(((p+1)*HB)>>1);
    $|        int aw=ab>>5;
    $|        unsigned lo=ts[aw?aw-1:words-1];
    $|        unsigned hi=(aw<words)?ts[aw]:0u;
    $|        unsigned stw=__funnelshift_l(hi,lo,ab&31)>>16;
    $|        unsigned z=stw*0x83DCD12Du, h;
    $|        asm("dp4a.u32.u32 %0, %1, 0x01010101, 1024;" : "=r"(h) : "r"(z));
    $|        w[q]=fmaf((float)h,0.00676727294921875f,-10.3828125f);
    $|      }
    $|      __half2 ha0=__float22half2_rn(make_float2(w[0],w[1]));
    $|      __half2 ha1=__float22half2_rn(make_float2(w[4],w[5]));
    $|      __half2 ha2=__float22half2_rn(make_float2(w[2],w[3]));
    $|      __half2 ha3=__float22half2_rn(make_float2(w[6],w[7]));
    $|      unsigned a0=*reinterpret_cast<unsigned*>(&ha0);
    $|      unsigned a1=*reinterpret_cast<unsigned*>(&ha1);
    $|      unsigned a2=*reinterpret_cast<unsigned*>(&ha2);
    $|      unsigned a3=*reinterpret_cast<unsigned*>(&ha3);
    $|      asm volatile(
    $|        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
    $|        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
    $|        : "+f"(d[ti][0]), "+f"(d[ti][1]), "+f"(d[ti][2]), "+f"(d[ti][3])
    $|        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    $|    }
    $|  }
    $|  int r0=2*tig, r1=r0+1;
    $|  #pragma unroll
    $|  for(int ti=0;ti<2;ti++){
    $|    int c0=(warp*2+ti)*16+gid;
    $|    if(r0<cnt){out_s[r0][c0]=d[ti][0];out_s[r0][c0+8]=d[ti][2];}
    $|    if(r1<cnt){out_s[r1][c0]=d[ti][1];out_s[r1][c0+8]=d[ti][3];}
    $|  }
    $|  __syncthreads();
    $|  int c=blockIdx.x*128+threadIdx.x;
    $|  for(int m=0;m<cnt;m++){
    $|    if constexpr(Partial){
    $|      pbuf[(long long)((s_ri[m]*14+s_ds[m])*4+part)*1152+c]=out_s[m][threadIdx.x];
    $|    }else{
    $|      float v=wht(out_s[m][threadIdx.x],tmp);
    $|      y[(long long)(s_ri[m]*os+s_ds[m])*full+shift+c]=B((v*(1.f/128.f))*float(__ldg(sv+shift+c)));
    $|    }
    $|  }
    $|}
    $|template<int R>
    $|__device__ __forceinline__ void head_tp_mma(const char* base,const Matrix* m,const float* hx,B* y,const Pair* p){
    $|  int row=blockIdx.y*R;
    $|  Matrix d=m[0];
    $|  const auto tr=(const unsigned*)(base+d.tr);
    $|  const auto sv=(const __half*)(base+d.sv)+int(p->rank)*64640;
    $|  dot_mma<12,R>(tr,hx+(long long)row*H,sv,y+(long long)row*64640,H,64640,1,0,64640);
    $|}
    $|OP mat_head_tp_2(const char* b,const Matrix* m,const float* x,B* y,const Pair* p){head_tp_mma<2>(b,m,x,y,p);}
    $|OP mat_head_tp_3(const char* b,const Matrix* m,const float* x,B* y,const Pair* p){head_tp_mma<3>(b,m,x,y,p);}
    $|OP mat_head_tp_4(const char* b,const Matrix* m,const float* x,B* y,const Pair* p){head_tp_mma<4>(b,m,x,y,p);}
    $|OP mat_head_tp_5(const char* b,const Matrix* m,const float* x,B* y,const Pair* p){head_tp_mma<5>(b,m,x,y,p);}
    $|OP mat_head_tp_6(const char* b,const Matrix* m,const float* x,B* y,const Pair* p){head_tp_mma<6>(b,m,x,y,p);}
    $|template<bool TP=false>
    $|__device__ __forceinline__ void project_mma8(const char* base,const Matrix* m,const int* ids,const float* hx,B* y,int rank=0){
    $|  int row=blockIdx.y*8, slot=row*gridDim.z+blockIdx.z;
    $|  Matrix d=matrix(m,ids,row);
    $|  if(d.tr<0)return;
    $|  bool packed=TP&&(gridDim.z==14);
    $|  int n=packed?1152:gridDim.x*128*(TP&&gridDim.z==1?2:1);
    $|  if(TP&&gridDim.z==8&&blockIdx.z/4!=rank)return;
    $|  int k=gridDim.z==14?H:gridDim.z==7?(TP?1152:2304):gridDim.z==8?4096:
    $|        n==4096||n==32768?1280:n==H?8192:H;
    $|  const auto tr=(const unsigned*)(base+d.tr);
    $|  auto sv=(const __half*)(base+d.sv);
    $|  int full=packed?n*2:n;
    $|  int shift=TP&&gridDim.z!=8&&gridDim.z!=7?rank*(full/2):0;
    $|  hx+=(long long)slot*k;y+=(long long)slot*full+shift;sv+=shift;
    $|  if(d.bits==5)dot_mma<5,8>(tr,hx,sv,y,k,n,gridDim.z,packed?0:shift,full);
    $|  else if(d.bits==6)dot_mma<6,8>(tr,hx,sv,y,k,n,gridDim.z,packed?0:shift,full);
    $|  else if(d.bits==8)dot_mma<8,8>(tr,hx,sv,y,k,n,gridDim.z,packed?0:shift,full);
    $|  else if(d.bits==10)dot_mma<10,8>(tr,hx,sv,y,k,n,gridDim.z,packed?0:shift,full);
    $|  else dot_mma<12,8>(tr,hx,sv,y,k,n,gridDim.z,packed?0:shift,full);
    $|}
    $|OP mat_eight(const char* b,const Matrix* m,const int* ids,const float* x,B* y){project_mma8<false>(b,m,ids,x,y);}
    $|OP mat_tp_eight(const char* b,const Matrix* m,const int* ids,const float* x,B* y,const Pair* p){project_mma8<true>(b,m,ids,x,y,p->rank);}
  code
}
