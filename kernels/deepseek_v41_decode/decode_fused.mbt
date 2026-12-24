///|
/// Pure MoonBit AOT CUDA codegen for fused decode kernels:
/// 1. Non-split fused routed Gate+Up+WHT+SwiGLU+WHT (`mat_moe_gu_fused_hb{5,6,8}`)
///    eliminating 106 MB/step of Split-K=4 partial DRAM traffic and LPDDR5X R/W turnaround.
/// 2. Shared-only GU merge (`mat_shared_gu_swiglu_transform`).
/// 3. L2-resident fused routed Down (`mat_moe_down_acc_hb{5,6,8}`).
/// 4. Fused router selection + grouping (`select6_group`, with opt-in top-p).
/// 5. Fused FP32 decode TP add + HC scatter (`tp_sum_dec_scatter`, `tp_sum_dec_finish_scatter`).
/// 6. Sharded replicated wq_a (`mat_wqa_shard_{1..6}_hb10`) + RoCE allgather.
fn decode_fused() -> String {
  let sb = StringBuilder()
  let body =
    $|// Warp-level 128-element WHT helper (returns 4 values per lane in v[0..3]).
    $|__device__ __forceinline__ void wht128_warp(const float* row,float (&v)[4]){
    $|  const int lane=threadIdx.x&31;
    $|  float t[4];
    $|  #pragma unroll
    $|  for(int q=0;q<4;q++)t[q]=row[32*q+lane];
    $|  #pragma unroll
    $|  for(int d=1;d<32;d*=2){
    $|    #pragma unroll
    $|    for(int q=0;q<4;q++){
    $|      float peer=__shfl_xor_sync(0xffffffffu,t[q],d);
    $|      t[q]=(lane&d)?peer-t[q]:t[q]+peer;
    $|    }
    $|  }
    $|  float a=t[0]+t[1], b=t[0]-t[1], c=t[2]+t[3], d=t[2]-t[3];
    $|  v[0]=a+c; v[1]=b+d; v[2]=a-c; v[3]=b-d;
    $|}
    $|// Warp-level 128-element WHT in-place from 4 register values per lane -> __half output.
    $|__device__ __forceinline__ void wht128_reg_to_half(float (&t)[4],__half* dst){
    $|  const int lane=threadIdx.x&31;
    $|  #pragma unroll
    $|  for(int d=1;d<32;d*=2){
    $|    #pragma unroll
    $|    for(int q=0;q<4;q++){
    $|      float peer=__shfl_xor_sync(0xffffffffu,t[q],d);
    $|      t[q]=(lane&d)?peer-t[q]:t[q]+peer;
    $|    }
    $|  }
    $|  float a=t[0]+t[1], b=t[0]-t[1], c=t[2]+t[3], d=t[2]-t[3];
    $|  float v[4]={a+c,b+d,a-c,b-d};
    $|  #pragma unroll
    $|  for(int q=0;q<4;q++)dst[q*32+lane]=__float2half_rn(v[q]);
    $|}
    $|// Helper: full K=5120 grouped EXL3 projection into out_s[8][128] using 3-stage cp.async.cg.
    $|template<int HB>
    $|__device__ __forceinline__ void dot_mma_grouped_k5120(
    $|    const unsigned* __restrict__ tr,const __half* __restrict__ hx,
    $|    int cnt,const int* s_hs,float (&out_s)[8][128]){
    $|  constexpr int words=HB*4;
    $|  constexpr int nt=1152/16, kt=H>>4;
    $|  const int warp=threadIdx.x>>5, wtid=threadIdx.x&31;
    $|  const int gid=wtid>>2, tig=wtid&3;
    $|  const int base_tile=blockIdx.x*8+warp*2;
    $|  const __half* hxp=(gid<cnt)?(hx+(long long)s_hs[gid]*H):nullptr;
    $|  __shared__ __align__(16) unsigned stage[4][3][2*words];
    $|  const unsigned* first=tr+base_tile*words;
    $|  const long long k_stride=(long long)nt*words;
    $|  float d[2][4]={};
    $|  auto load=[&](int slot,int t){
    $|    if(wtid<words/2 && t<kt){
    $|      unsigned sm=__cvta_generic_to_shared(stage[warp][slot]+4*wtid);
    $|      const unsigned* gm=first+k_stride*t+4*wtid;
    $|      asm volatile("cp.async.cg.shared.global [%0],[%1],16;"::"r"(sm),"l"(gm):"memory");
    $|    }
    $|    asm volatile("cp.async.commit_group;":::"memory");
    $|  };
    $|  load(0,0);
    $|  load(1,1);
    $|  #pragma unroll 1
    $|  for(int t=0;t<kt;t++){
    $|    int slot=t%3;
    $|    load((t+2)%3,t+2);
    $|    asm volatile("cp.async.wait_group 2;":::"memory");
    $|    __syncwarp();
    $|    const unsigned* st=stage[warp][slot];
    $|    Packet<HB> left(st,wtid),right(st+words,wtid);
    $|    __syncwarp();
    $|    int i=t<<4;
    $|    unsigned b0=0u, b1=0u;
    $|    if(hxp){
    $|      b0=__ldg(reinterpret_cast<const unsigned*>(hxp+i+2*tig));
    $|      b1=__ldg(reinterpret_cast<const unsigned*>(hxp+i+2*tig+8));
    $|    }
    $|    #pragma unroll
    $|    for(int ti=0;ti<2;ti++){
    $|      unsigned frag[4];
    $|      (ti?right:left).fragments(frag);
    $|      asm volatile(
    $|        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
    $|        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
    $|        : "+f"(d[ti][0]), "+f"(d[ti][1]), "+f"(d[ti][2]), "+f"(d[ti][3])
    $|        : "r"(frag[0]), "r"(frag[2]), "r"(frag[1]), "r"(frag[3]), "r"(b0), "r"(b1));
    $|    }
    $|  }
    $|  asm volatile("cp.async.wait_group 0;":::"memory");
    $|  int r0=2*tig, r1=r0+1;
    $|  #pragma unroll
    $|  for(int ti=0;ti<2;ti++){
    $|    int c0=(warp*2+ti)*16+gid;
    $|    if(r0<cnt){out_s[r0][c0]=d[ti][0];out_s[r0][c0+8]=d[ti][2];}
    $|    if(r1<cnt){out_s[r1][c0]=d[ti][1];out_s[r1][c0+8]=d[ti][3];}
    $|  }
    $|  __syncthreads();
    $|}
    $|// Non-split fused routed Gate+Up+WHT+SwiGLU+w2.su+WHT -> hx_down (grid_x=9, grid_y=jobs, block_x=128).
    $|// Zero Split-K partial DRAM writes; eliminates 106 MB/step split traffic and LPDDR5X R/W turnaround.
    $|template<int HB>
    $|__device__ __forceinline__ void mat_moe_gu_fused_impl(
    $|    const char* b,const Matrix* m,const int* u_eid,const int* u_count,
    $|    const int* u_slots,const __half* hx_in,__half* hx_out,const Pair* p){
    $|  int job=blockIdx.y;
    $|  int e=u_eid[job];
    $|  if(e<0)return;
    $|  Matrix d0=m[3*e+0], d1=m[3*e+1], d2=m[3*e+2];
    $|  if(d0.bits!=HB)return;
    $|  __shared__ int s_ri[8], s_ds[8], s_hs_g[8], s_hs_u[8];
    $|  int cnt=u_count[job];
    $|  if(threadIdx.x<cnt){
    $|    int pick=u_slots[job*8+threadIdx.x], r=pick/6, j=pick%6;
    $|    s_ri[threadIdx.x]=r;
    $|    s_ds[threadIdx.x]=j;
    $|    s_hs_g[threadIdx.x]=r*14+2*j;
    $|    s_hs_u[threadIdx.x]=r*14+2*j+1;
    $|  }
    $|  __syncthreads();
    $|  __shared__ float out_g[8][128], out_u[8][128];
    $|  dot_mma_grouped_k5120<HB>(reinterpret_cast<const unsigned*>(b+d0.tr),hx_in,cnt,s_hs_g,out_g);
    $|  dot_mma_grouped_k5120<HB>(reinterpret_cast<const unsigned*>(b+d1.tr),hx_in,cnt,s_hs_u,out_u);
    $|  const int warp=threadIdx.x>>5, lane=threadIdx.x&31;
    $|  const int shift=int(p->rank)*1152, base=blockIdx.x*128;
    $|  const __half* sv0=reinterpret_cast<const __half*>(b+d0.sv)+shift+base;
    $|  const __half* sv1=reinterpret_cast<const __half*>(b+d1.sv)+shift+base;
    $|  const __half* su2=reinterpret_cast<const __half*>(b+d2.su)+shift+base;
    $|  for(int mm=warp;mm<cnt;mm+=4){
    $|    float gv[4], uv[4], act[4];
    $|    wht128_warp(out_g[mm],gv);
    $|    wht128_warp(out_u[mm],uv);
    $|    #pragma unroll
    $|    for(int q=0;q<4;q++){
    $|      int i=q*32+lane;
    $|      B gb=B((gv[q]*(1.f/128.f))*float(__ldg(sv0+i)));
    $|      B ub=B((uv[q]*(1.f/128.f))*float(__ldg(sv1+i)));
    $|      act[q]=down_input(gb,ub,__ldg(su2+i));
    $|    }
    $|    wht128_reg_to_half(act,hx_out+(long long)(s_ri[mm]*7+s_ds[mm])*1152+base);
    $|  }
    $|}
    $|OP mat_moe_gu_fused_hb5(const char* b,const Matrix* m,const int* ue,const int* um,const int* us,const __half* hi,__half* ho,const Pair* p){mat_moe_gu_fused_impl<5>(b,m,ue,um,us,hi,ho,p);}
    $|OP mat_moe_gu_fused_hb6(const char* b,const Matrix* m,const int* ue,const int* um,const int* us,const __half* hi,__half* ho,const Pair* p){mat_moe_gu_fused_impl<6>(b,m,ue,um,us,hi,ho,p);}
    $|OP mat_moe_gu_fused_hb8(const char* b,const Matrix* m,const int* ue,const int* um,const int* us,const __half* hi,__half* ho,const Pair* p){mat_moe_gu_fused_impl<8>(b,m,ue,um,us,hi,ho,p);}
    $|// Shared-only GU Split-K=16 merge + SwiGLU + w2.su + WHT -> hx slot 6 (grid_x=9, grid_y=rows, grid_z=1).
    $|OP mat_shared_gu_swiglu_transform(
    $|    const char* b,const Matrix* m,const float* sh_pbuf,__half* hx,const Pair* p){
    $|  int r=blockIdx.y, c=blockIdx.x*128+threadIdx.x;
    $|  int shift=int(p->rank)*1152;
    $|  const float* gp=sh_pbuf+(long long)(r*2*16)*1152+c;
    $|  const float* up=sh_pbuf+(long long)((r*2+1)*16)*1152+c;
    $|  float g_sum=0.f, u_sum=0.f;
    $|  #pragma unroll
    $|  for(int s=0;s<16;s++){g_sum+=gp[(long long)s*1152];u_sum+=up[(long long)s*1152];}
    $|  __shared__ float scratch[128];
    $|  Matrix d0=m[3*384+0], d1=m[3*384+1], d2=m[3*384+2];
    $|  float gv=wht(g_sum,scratch);
    $|  B gb=B((gv*(1.f/128.f))*float(__ldg(reinterpret_cast<const __half*>(b+d0.sv)+shift+c)));
    $|  float uv=wht(u_sum,scratch);
    $|  B ub=B((uv*(1.f/128.f))*float(__ldg(reinterpret_cast<const __half*>(b+d1.sv)+shift+c)));
    $|  float v=down_input(gb,ub,__ldg(reinterpret_cast<const __half*>(b+d2.su)+shift+c));
    $|  hx[(long long)(r*7+6)*1152+c]=__float2half_rn(wht(v,scratch));
    $|}
    $|// L2-resident fused routed Down accumulation directly into oa_sum (rows<=6: oa_sum is only 122 KB!).
    $|template<int HB>
    $|__device__ __forceinline__ void mat_moe_down_acc_impl(
    $|    const char* b,const Matrix* m,const int* u_eid,const int* u_count,
    $|    const int* u_slots,const __half* hx,const float* prob,float* oa_sum){
    $|  int job=blockIdx.y;
    $|  int e=u_eid[job];
    $|  if(e<0)return;
    $|  Matrix d=m[3*e+2];
    $|  if(d.bits!=HB)return;
    $|  __shared__ int s_ri[8], s_ds[8], s_hs[8];
    $|  int cnt=load_members(u_count,u_slots,job,2,s_ri,s_ds,s_hs);
    $|  constexpr int words=HB*4;
    $|  constexpr int nt=H/16, kt=1152>>4;
    $|  const int warp=threadIdx.x>>5, wtid=threadIdx.x&31;
    $|  const int gid=wtid>>2, tig=wtid&3;
    $|  const int base_tile=blockIdx.x*8+warp*2;
    $|  const __half* hxp=(gid<cnt)?(hx+(long long)s_hs[gid]*1152):nullptr;
    $|  __shared__ float out_s[8][128];
    $|  __shared__ __align__(16) unsigned stage[4][3][2*words];
    $|  const unsigned* first=reinterpret_cast<const unsigned*>(b+d.tr)+base_tile*words;
    $|  const long long k_stride=(long long)nt*words;
    $|  float acc[2][4]={};
    $|  auto load=[&](int slot,int t){
    $|    if(wtid<words/2 && t<kt){
    $|      unsigned sm=__cvta_generic_to_shared(stage[warp][slot]+4*wtid);
    $|      const unsigned* gm=first+k_stride*t+4*wtid;
    $|      asm volatile("cp.async.cg.shared.global [%0],[%1],16;"::"r"(sm),"l"(gm):"memory");
    $|    }
    $|    asm volatile("cp.async.commit_group;":::"memory");
    $|  };
    $|  load(0,0);
    $|  load(1,1);
    $|  #pragma unroll 1
    $|  for(int t=0;t<kt;t++){
    $|    int slot=t%3;
    $|    load((t+2)%3,t+2);
    $|    asm volatile("cp.async.wait_group 2;":::"memory");
    $|    __syncwarp();
    $|    const unsigned* st=stage[warp][slot];
    $|    Packet<HB> left(st,wtid),right(st+words,wtid);
    $|    __syncwarp();
    $|    int i=t<<4;
    $|    unsigned b0=0u, b1=0u;
    $|    if(hxp){
    $|      b0=__ldg(reinterpret_cast<const unsigned*>(hxp+i+2*tig));
    $|      b1=__ldg(reinterpret_cast<const unsigned*>(hxp+i+2*tig+8));
    $|    }
    $|    #pragma unroll
    $|    for(int ti=0;ti<2;ti++){
    $|      unsigned frag[4];
    $|      (ti?right:left).fragments(frag);
    $|      asm volatile(
    $|        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
    $|        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
    $|        : "+f"(acc[ti][0]), "+f"(acc[ti][1]), "+f"(acc[ti][2]), "+f"(acc[ti][3])
    $|        : "r"(frag[0]), "r"(frag[2]), "r"(frag[1]), "r"(frag[3]), "r"(b0), "r"(b1));
    $|    }
    $|  }
    $|  asm volatile("cp.async.wait_group 0;":::"memory");
    $|  int r0=2*tig, r1=r0+1;
    $|  #pragma unroll
    $|  for(int ti=0;ti<2;ti++){
    $|    int c0=(warp*2+ti)*16+gid;
    $|    if(r0<cnt){out_s[r0][c0]=acc[ti][0];out_s[r0][c0+8]=acc[ti][2];}
    $|    if(r1<cnt){out_s[r1][c0]=acc[ti][1];out_s[r1][c0+8]=acc[ti][3];}
    $|  }
    $|  __syncthreads();
    $|  int base=blockIdx.x*128;
    $|  const __half* sv=reinterpret_cast<const __half*>(b+d.sv)+base;
    $|  for(int mm=warp;mm<cnt;mm+=4){
    $|    float w=prob[s_ri[mm]*6+s_ds[mm]];
    $|    if(w!=0.f)add_wht128_f32(out_s[mm],sv,oa_sum+(long long)s_ri[mm]*H+base,w);
    $|  }
    $|}
    $|OP mat_moe_down_acc_hb5(const char* b,const Matrix* m,const int* ue,const int* um,const int* us,const __half* hx,const float* pr,float* oa){mat_moe_down_acc_impl<5>(b,m,ue,um,us,hx,pr,oa);}
    $|OP mat_moe_down_acc_hb6(const char* b,const Matrix* m,const int* ue,const int* um,const int* us,const __half* hx,const float* pr,float* oa){mat_moe_down_acc_impl<6>(b,m,ue,um,us,hx,pr,oa);}
    $|OP mat_moe_down_acc_hb8(const char* b,const Matrix* m,const int* ue,const int* um,const int* us,const __half* hx,const float* pr,float* oa){mat_moe_down_acc_impl<8>(b,m,ue,um,us,hx,pr,oa);}
    $|// Initialize oa_sum with shared expert Down Split-K=4 merge (used before mat_moe_down_acc_hb*).
    $|OP init_oa_shared(const char* b,const Matrix* m,const float* sh_tmp,float* oa_sum){
    $|  int r=blockIdx.y, c=blockIdx.x*128+threadIdx.x;
    $|  const float* src=sh_tmp+(long long)(r*4)*H+c;
    $|  float sum=src[0]+src[H]+src[2*H]+src[3*H];
    $|  Matrix d=m[3*384+2];
    $|  __shared__ float scratch[128];
    $|  float v=wht(sum,scratch);
    $|  oa_sum[(long long)r*H+c]=float(B((v*(1.f/128.f))*float(__ldg(reinterpret_cast<const __half*>(b+d.sv)+c))));
    $|}
    $|// Fused select6 + group_experts for decode (rows <= 6, grid_x=1, grid_y=1, block_x=256).
    $|// Warps 0..rows-1 select top-6 experts per row in parallel, then all 256 threads run make_jobs!
    $|OP select6_group(
    $|    const float* logits,const __half* bias,int* ids,float* weight,const float* vl,
    $|    int* eid,int* count,int* members,const int* tok){
    $|  const int rows=tok[3];
    $|  const int warp=threadIdx.x>>5, lane=threadIdx.x&31;
    $|  __shared__ float s_val[6][384], s_key[6][384];
    $|  if(warp<rows){
    $|    const float* lg=logits+warp*384;
    $|    int* id_out=ids+warp*6;
    $|    float* w_out=weight+warp*6;
    $|    bool is_vis=(tok[4*warp]&0xfffff)==129280;
    $|    for(int j=lane;j<384;j+=32){
    $|      float x=lg[j];
    $|      float v=sqrtf(fmaxf(x,0.f)+log1pf(expf(-fabsf(x))));
    $|      s_val[warp][j]=v;
    $|      s_key[warp][j]=v+(is_vis?vl[j]:float(bias[j]));
    $|    }
    $|    float total=1.e-20f;
    $|    for(int slot=0;slot<6;slot++){
    $|      __syncwarp();
    $|      int id=lane; float best=s_key[warp][lane];
    $|      #pragma unroll
    $|      for(int j=lane+32;j<384;j+=32){
    $|        if(s_key[warp][j]>best){best=s_key[warp][j];id=j;}
    $|      }
    $|      for(int d=16;d;d>>=1){
    $|        int other=__shfl_xor_sync(0xffffffff,id,d);
    $|        float v=__shfl_xor_sync(0xffffffff,best,d);
    $|        if(v>best||(best==v&&other<id)){best=v;id=other;}
    $|      }
    $|      if(!lane){id_out[slot]=id;total+=s_val[warp][id];s_key[warp][id]=-INFINITY;}
    $|    }
    $|    if(!lane){
    $|      for(int j=0;j<6;j++)w_out[j]=1.5f*(s_val[warp][id_out[j]]/total);
    $|    }
    $|  }
    $|  __syncthreads();
    $|  // Lightweight rows<=6 job builder (mask[384] + base[384] = 3 KB vs 30.7 KB in make_jobs).
    $|  __shared__ unsigned mask[384];
    $|  __shared__ int base[384], leaders[8];
    $|  int tid=threadIdx.x, size=rows*6;
    $|  for(int e=tid;e<384;e+=256)mask[e]=0u;
    $|  if(tid<size)eid[tid]=-1;
    $|  __syncthreads();
    $|  if(tid<size){
    $|    int e=ids[tid];
    $|    if(e>=0)atomicOr(&mask[e],1u<<(tid/6));
    $|  }
    $|  __syncthreads();
    $|  int e=tid<size?ids[tid]:-1;
    $|  int ordinal=0, total=0;
    $|  if(e>=0){
    $|    unsigned m=mask[e], bit=1u<<(tid/6);
    $|    total=__popc(m);
    $|    ordinal=__popc(m&(bit-1u));
    $|  }
    $|  bool lead=(e>=0 && ordinal==0);
    $|  unsigned votes=__ballot_sync(0xffffffffu,lead);
    $|  if(!lane)leaders[warp]=__popc(votes);
    $|  __syncthreads();
    $|  if(lead){
    $|    int job=__popc(votes&((1u<<lane)-1u));
    $|    for(int w=0;w<warp;++w)job+=leaders[w];
    $|    base[e]=job;
    $|    eid[job]=e;
    $|    count[job]=total;
    $|  }
    $|  __syncthreads();
    $|  if(e>=0)members[base[e]*8+ordinal]=tid;
    $|}
    $|// Fused FP32 decode TP add + HC scatter (eliminates 43 launches/step + oa_sum reload, 100% FP32 exact).
    $|OP tp_sum_dec_scatter(const uint4* const* received,const float* local,B* x,const float* mix){
    $|  int row=blockIdx.y, i=blockIdx.x*256+threadIdx.x;
    $|  if(i>=H)return;
    $|  const float* peer=reinterpret_cast<const float*>(*received)+(long long)row*H;
    $|  float yi=local[(long long)row*H+i]+peer[i];
    $|  scatter_column(x,mix,i,yi);
    $|}
    $|// Fused FP32 decode TP add + HC scatter + next collapse/RMSNorm (grid=(20,rows), block=256).
    $|// Eliminates standalone collapse launch and full 4*H residual DRAM re-read.
    $|OP tp_sum_dec_scatter_collapse(
    $|    const uint4* const* received,const float* local,B* x,const float* mix,
    $|    const B* norm,B* y_out,float* rms_buf,unsigned* ticket){
    $|  const int row=blockIdx.y, tid=threadIdx.x, c=blockIdx.x*256+tid;
    $|  const float* peer=reinterpret_cast<const float*>(*received)+(long long)row*H;
    $|  float yi=local[(long long)row*H+c]+peer[c];
    $|  B* xr=x+(long long)row*4*H;
    $|  const float* mp=mix+row*25;
    $|  float a[4], xn[4];
    $|  #pragma unroll
    $|  for(int j=0;j<4;j++)a[j]=float(xr[j*H+c]);
    $|  #pragma unroll
    $|  for(int j=0;j<4;j++){
    $|    float t=mp[4+j]*yi;
    $|    #pragma unroll
    $|    for(int k=0;k<4;k++)t+=mp[8+4*k+j]*a[k];
    $|    B bv=B(t);
    $|    xr[j*H+c]=bv;
    $|    xn[j]=float(bv);
    $|  }
    $|  float ct=mp[0]*xn[0]+mp[1]*xn[1]+mp[2]*xn[2]+mp[3]*xn[3];
    $|  B ob=B(ct);
    $|  y_out[(long long)row*H+c]=ob;
    $|  float u=float(ob);
    $|  float s=sum256(u*u);
    $|  if(tid==0)rms_buf[row*40+blockIdx.x]=s;
    $|  __threadfence();
    $|  __syncthreads();
    $|  __shared__ int last;
    $|  if(tid==0)last=atomicInc(ticket+row,19)==19;
    $|  __syncthreads();
    $|  if(!last)return;
    $|  __threadfence();
    $|  __shared__ float s_inv;
    $|  if(tid<32){
    $|    float ps=(tid<20)?ld_cg(rms_buf+row*40+tid):0.f;
    $|    #pragma unroll
    $|    for(int d=16;d;d>>=1)ps+=__shfl_xor_sync(0xffffffffu,ps,d);
    $|    if(tid==0)s_inv=rsqrtf(ps/H+1.e-20f);
    $|  }
    $|  __syncthreads();
    $|  float inv=s_inv;
    $|  uint4* yv=reinterpret_cast<uint4*>(y_out+(long long)row*H);
    $|  const uint4* nv=reinterpret_cast<const uint4*>(norm);
    $|  for(int i=tid;i<H/8;i+=256){
    $|    uint4 cur=ld_cg_u4(yv+i), nw=__ldg(nv+i);
    $|    B* cb=reinterpret_cast<B*>(&cur);
    $|    const B* nb=reinterpret_cast<const B*>(&nw);
    $|    #pragma unroll
    $|    for(int q=0;q<8;q++)cb[q]=B(float(cb[q])*inv*float(nb[q]));
    $|    yv[i]=cur;
    $|  }
    $|}
    $|// Fused FP32 decode TP add + WHT + sv scale + HC scatter for wo_b (eliminates 43 launches/step).
    $|OP tp_sum_dec_finish_scatter(
    $|    const char* b,const Matrix* m,const uint4* const* received,const float* local,B* x,const float* mix){
    $|  int row=blockIdx.y, c=blockIdx.x*128+threadIdx.x;
    $|  const float* peer=reinterpret_cast<const float*>(*received)+(long long)row*H;
    $|  float sum=local[(long long)row*H+c]+peer[c];
    $|  __shared__ float scratch[128];
    $|  float v=wht(sum,scratch);
    $|  float yi=float(B((v*(1.f/128.f))*float(__ldg(reinterpret_cast<const __half*>(b+m[0].sv)+c))));
    $|  scatter_column(x,mix,c,yi);
    $|}
    $|// Fused FP32 decode TP add + WHT + sv scale + HC scatter + next collapse/RMSNorm (grid=(40,rows), block=128).
    $|OP tp_sum_dec_finish_scatter_collapse(
    $|    const char* b,const Matrix* m,const uint4* const* received,const float* local,B* x,const float* mix,
    $|    const B* norm,B* y_out,float* rms_buf,unsigned* ticket){
    $|  const int row=blockIdx.y, tid=threadIdx.x, c=blockIdx.x*128+tid;
    $|  const float* peer=reinterpret_cast<const float*>(*received)+(long long)row*H;
    $|  float sum=local[(long long)row*H+c]+peer[c];
    $|  __shared__ float scratch[128];
    $|  float v=wht(sum,scratch);
    $|  float yi=float(B((v*(1.f/128.f))*float(__ldg(reinterpret_cast<const __half*>(b+m[0].sv)+c))));
    $|  B* xr=x+(long long)row*4*H;
    $|  const float* mp=mix+row*25;
    $|  float a[4], xn[4];
    $|  #pragma unroll
    $|  for(int j=0;j<4;j++)a[j]=float(xr[j*H+c]);
    $|  #pragma unroll
    $|  for(int j=0;j<4;j++){
    $|    float t=mp[4+j]*yi;
    $|    #pragma unroll
    $|    for(int k=0;k<4;k++)t+=mp[8+4*k+j]*a[k];
    $|    B bv=B(t);
    $|    xr[j*H+c]=bv;
    $|    xn[j]=float(bv);
    $|  }
    $|  float ct=mp[0]*xn[0]+mp[1]*xn[1]+mp[2]*xn[2]+mp[3]*xn[3];
    $|  B ob=B(ct);
    $|  y_out[(long long)row*H+c]=ob;
    $|  float u=float(ob);
    $|  float s=u*u;
    $|  #pragma unroll
    $|  for(int d=16;d;d>>=1)s+=__shfl_xor_sync(0xffffffffu,s,d);
    $|  __syncthreads();
    $|  if(!(tid&31))scratch[tid>>5]=s;
    $|  __syncthreads();
    $|  if(tid==0)rms_buf[row*40+blockIdx.x]=(scratch[0]+scratch[1])+(scratch[2]+scratch[3]);
    $|  __threadfence();
    $|  __syncthreads();
    $|  __shared__ int last;
    $|  if(tid==0)last=atomicInc(ticket+row,39)==39;
    $|  __syncthreads();
    $|  if(!last)return;
    $|  __threadfence();
    $|  if(tid<32){
    $|    float ps=ld_cg(rms_buf+row*40+tid)+(tid<8?ld_cg(rms_buf+row*40+32+tid):0.f);
    $|    #pragma unroll
    $|    for(int d=16;d;d>>=1)ps+=__shfl_xor_sync(0xffffffffu,ps,d);
    $|    if(tid==0)scratch[0]=rsqrtf(ps/H+1.e-20f);
    $|  }
    $|  __syncthreads();
    $|  float inv=scratch[0];
    $|  uint4* yv=reinterpret_cast<uint4*>(y_out+(long long)row*H);
    $|  const uint4* nv=reinterpret_cast<const uint4*>(norm);
    $|  for(int i=tid;i<H/8;i+=128){
    $|    uint4 cur=ld_cg_u4(yv+i), nw=__ldg(nv+i);
    $|    B* cb=reinterpret_cast<B*>(&cur);
    $|    const B* nb=reinterpret_cast<const B*>(&nw);
    $|    #pragma unroll
    $|    for(int q=0;q<8;q++)cb[q]=B(float(cb[q])*inv*float(nb[q]));
    $|    yv[i]=cur;
    $|  }
    $|}
    $|// Sharded replicated wq_a: each rank computes 640 outputs (5 blocks), then allgather 7.6 KB over RoCE.
    $|template<int R>
    $|__device__ __forceinline__ void mat_wqa_shard_impl(
    $|    const char* b,const Matrix* m,const __half* hx,B* y,const Pair* p){
    $|  int shift=int(p->rank)*640;
    $|  Matrix d=m[0];
    $|  const auto tr=reinterpret_cast<const unsigned*>(b+d.tr);
    $|  const auto sv=reinterpret_cast<const __half*>(b+d.sv)+shift;
    $|  dot_mma<10,R,false,4>(tr,hx,sv,y+shift,H,1280,1,shift,1280);
    $|}
    $|OP tp_allgather_wqa(const Pair* p,B* y,const int* tok){
    $|  int rows=tok[3], rank=int(p->rank), peer_rank=1-rank;
    $|  int half_u4=rows*(640/8);
    $|  uint4* tx=p->tx;
    $|  for(int idx=threadIdx.x;idx<half_u4;idx+=blockDim.x){
    $|    int r=idx/(640/8), col=idx%(640/8);
    $|    tx[idx]=reinterpret_cast<const uint4*>(y+(long long)r*1280+rank*640)[col];
    $|  }
    $|  const uint4* rx=exchange_pair(p,half_u4);
    $|  for(int idx=threadIdx.x;idx<half_u4;idx+=blockDim.x){
    $|    int r=idx/(640/8), col=idx%(640/8);
    $|    reinterpret_cast<uint4*>(y+(long long)r*1280+peer_rank*640)[col]=rx[idx];
    $|  }
    $|}
    $|
  sb.write_string(body)
  for r in [1, 2, 3, 4, 5, 6] {
    sb.write_string(
      "OP mat_wqa_shard_\{r}_hb10(const char* b,const Matrix* m,const __half* hx,B* y,const Pair* p){mat_wqa_shard_impl<\{r}>(b,m,hx,y,p);}\n",
    )
  }
  sb.to_string()
}
