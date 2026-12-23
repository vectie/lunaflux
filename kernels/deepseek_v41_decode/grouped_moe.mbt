///|
/// Pure MoonBit AOT CUDA generator for Expert-Grouped Multi-Row MoE verification
/// (`rows = 1..6`) and 8-row grouped prefill (`rows = 8, 32`).
/// Uses Blackwell Tensor Core `dot_mma_grouped` (`m16n8k16`) with `__shared__`
/// job tables (`STACK:0`) and register-resident EXL3 packets.
fn grouped_moe() -> String {
  let code =
    $|// A 256-thread CTA folds up to 128 prompt rows (768 picks) across all
    $|// 384 experts before dividing each expert's members into 1..8-row MMA tiles.
    $|// A member encodes the original row * 6 + route slot.
    $|// Only the row mask uses atomics. Job order follows the original picks.
    $|__device__ __forceinline__ void make_jobs(const int* ids,int* eid,int* count,int* members,int rows){
    $|  __shared__ unsigned mask[384][4];
    $|  __shared__ int base[384][16], leaders[8], offset;
    $|  int tid=threadIdx.x, warp=tid>>5, lane=tid&31, size=rows*6;
    $|  for(int k=tid;k<384*4;k+=256)mask[k>>2][k&3]=0u;
    $|  for(int i=tid;i<size;i+=256)eid[i]=-1;
    $|  if(!tid)offset=0;
    $|  __syncthreads();
    $|  for(int i=tid;i<size;i+=256){
    $|    int e=ids[i];
    $|    if(e>=0){
    $|      int r=i/6;
    $|      atomicOr(&mask[e][r>>5],1u<<(r&31));
    $|    }
    $|  }
    $|  __syncthreads();
    $|  for(int start=0;start<size;start+=256){
    $|    int i=start+tid;
    $|    int e=i<size?ids[i]:-1;
    $|    int ordinal=0, total=0;
    $|    if(e>=0){
    $|      int r=i/6, w=r>>5;
    $|      unsigned m0=mask[e][0], m1=mask[e][1], m2=mask[e][2], m3=mask[e][3];
    $|      unsigned bit=1u<<(r&31);
    $|      total=__popc(m0)+__popc(m1)+__popc(m2)+__popc(m3);
    $|      ordinal=__popc(mask[e][w]&(bit-1u));
    $|      if(w>0)ordinal+=__popc(m0);
    $|      if(w>1)ordinal+=__popc(m1);
    $|      if(w>2)ordinal+=__popc(m2);
    $|    }
    $|    bool lead=e>=0 && (ordinal&7)==0;
    $|    unsigned votes=__ballot_sync(0xffffffffu,lead);
    $|    if(!lane)leaders[warp]=__popc(votes);
    $|    __syncthreads();
    $|    int base_off=offset;
    $|    if(lead){
    $|      int job=base_off+__popc(votes&((1u<<lane)-1u));
    $|      for(int w=0;w<warp;++w)job+=leaders[w];
    $|      base[e][ordinal>>3]=job;
    $|      eid[job]=e;
    $|      count[job]=min(8,total-ordinal);
    $|    }
    $|    __syncthreads();
    $|    if(!tid){
    $|      int sum=0;
    $|      for(int w=0;w<8;++w)sum+=leaders[w];
    $|      offset=base_off+sum;
    $|    }
    $|    __syncthreads();
    $|    if(e>=0)members[base[e][ordinal>>3]*8+(ordinal&7)]=i;
    $|    __syncthreads();
    $|  }
    $|}
    $|OP group_experts(const int* ids,int* eid,int* count,int* members,const int* tok){
    $|  make_jobs(ids,eid,count,members,tok[3]);
    $|}
    $|// A full 64-row job needs seven count bits. Reserve the same number
    $|// in the producer and in both of its projection consumers.
    $|template<int Tile>
    $|__device__ __forceinline__ void group_rows(const int* ids,int* job_eid,int* job_meta,int* members,const int* tok){
    $|  static_assert(Tile==32 || Tile==64);
    $|  constexpr int count_bits=Tile==64?7:6;
    $|  __shared__ int hist[384], off[384];
    $|  int tid=threadIdx.x, rows=tok[3], size=rows*6;
    $|  int max_jobs=min(size,384+size/Tile);
    $|  for(int e=tid;e<384;e+=256)hist[e]=0;
    $|  for(int j=tid;j<max_jobs;j+=256)job_eid[j]=-1;
    $|  __syncthreads();
    $|  for(int i=tid;i<size;i+=256){
    $|    int e=ids[i];
    $|    if(e>=0)atomicAdd(hist+e,1);
    $|  }
    $|  __syncthreads();
    $|  // Exclusive scan of (jobs, members). Six warps handle 384 experts.
    $|  // Even 4096*6 members fit in the lower half without a carry.
    $|  __shared__ int sums[6];
    $|  int warp=tid>>5, lane=tid&31;
    $|  if(warp<6){
    $|    int a=hist[2*tid], b=hist[2*tid+1];
    $|    int pair=(a+b)+(((a+Tile-1)/Tile+(b+Tile-1)/Tile)<<16);
    $|    int prefix=pair;
    $|    #pragma unroll
    $|    for(int d=1;d<32;d*=2){
    $|      int prev=__shfl_up_sync(0xffffffffu,prefix,d);
    $|      if(lane>=d)prefix+=prev;
    $|    }
    $|    if(lane==31)sums[warp]=prefix;
    $|    off[2*tid]=prefix-pair;
    $|  }
    $|  __syncthreads();
    $|  if(warp<6){
    $|    int v=off[2*tid];
    $|    for(int w=0;w<warp;w++)v+=sums[w];
    $|    int sum=v&65535, job=v>>16;
    $|    for(int e=2*tid;e<2*tid+2;e++){
    $|      int c=hist[e];
    $|      off[e]=sum;
    $|      for(int j=0;j<c;j+=Tile){
    $|        job_eid[job]=e;
    $|        job_meta[job++]=((sum+j)<<count_bits)|min(Tile,c-j);
    $|      }
    $|      sum+=c;
    $|    }
    $|  }
    $|  __syncthreads();
    $|  for(int i=tid;i<size;i+=256){
    $|    int e=ids[i];
    $|    if(e>=0){
    $|      int pos=atomicAdd(off+e,1);
    $|      members[pos]=i;
    $|    }
    $|  }
    $|}
    $|OP group_experts_prefill(const int* ids,int* e,int* m,int* s,const int* t){group_rows<32>(ids,e,m,s,t);}
    $|OP group_experts_prefill64(const int* ids,int* e,int* m,int* s,const int* t){group_rows<64>(ids,e,m,s,t);}
    $|// Job metadata is shared by the four warps in the projection block.
    $|__device__ __forceinline__ int load_members(const int* count,const int* members,int job,int branch,int* ri,int* ds,int* hs){
    $|  int m=threadIdx.x, n=count[job];
    $|  if(m<n){
    $|    int pick=members[job*8+m], r=pick/6, j=pick%6;
    $|    int slot=branch<2?2*j+branch:j;
    $|    ri[m]=r;ds[m]=slot;hs[m]=r*(branch<2?14:7)+slot;
    $|  }
    $|  __syncthreads();
    $|  return n;
    $|}
    $|// Tensor Core Split-K = 4 routed MoE w1/w3 (grid_x=9, grid_y=jobs*4, grid_z=2, STACK:0).
    $|template<int HB>
    $|__device__ __forceinline__ void mat_moe_gu_split_impl(
    $|    const char* b,const Matrix* m,const int* u_eid,const int* u_count,
    $|    const int* u_slots,const __half* hx,float* pbuf){
    $|  int job=blockIdx.y>>2, part=blockIdx.y&3;
    $|  int e=u_eid[job];
    $|  if(e<0)return;
    $|  int branch=blockIdx.z;
    $|  Matrix d=m[3*e+branch];
    $|  if(d.bits!=HB)return;
    $|  __shared__ int s_ri[8], s_ds[8], s_hs[8];
    $|  int s_cnt=load_members(u_count,u_slots,job,branch,s_ri,s_ds,s_hs);
    $|  int k=H/4, ks=k*part;
    $|  const auto tr=reinterpret_cast<const unsigned*>(b+d.tr)+(long long)ks*1152*HB/64;
    $|  dot_mma_grouped<HB,true>(tr,hx,nullptr,nullptr,pbuf,H,ks,k,1152,2304,0,14,part,s_cnt,s_ri,s_ds,s_hs);
    $|}
    $|OP mat_moe_gu_hb5(const char* b,const Matrix* m,const int* ue,const int* um,const int* us,const __half* hx,float* pbuf){mat_moe_gu_split_impl<5>(b,m,ue,um,us,hx,pbuf);}
    $|OP mat_moe_gu_hb6(const char* b,const Matrix* m,const int* ue,const int* um,const int* us,const __half* hx,float* pbuf){mat_moe_gu_split_impl<6>(b,m,ue,um,us,hx,pbuf);}
    $|OP mat_moe_gu_hb8(const char* b,const Matrix* m,const int* ue,const int* um,const int* us,const __half* hx,float* pbuf){mat_moe_gu_split_impl<8>(b,m,ue,um,us,hx,pbuf);}
    $|OP mat_moe_gu_merge(const char* b,const Matrix* m,const int* ids,const float* pbuf,B* gu,const Pair* p){
    $|  int r=blockIdx.y, ds=blockIdx.z;
    $|  int e=ids[r*6+ds/2];
    $|  if(e<0)return;
    $|  Matrix d=m[3*e+(ds&1)];
    $|  int c=blockIdx.x*128+threadIdx.x;
    $|  const float* src=pbuf+(long long)((r*14+ds)*4)*1152+c;
    $|  float sum=src[0]+src[1152]+src[2304]+src[3456];
    $|  __shared__ float scratch[128];
    $|  float v=wht(sum,scratch);
    $|  int shift=int(p->rank)*1152;
    $|  gu[(long long)(r*14+ds)*2304+shift+c]=B((v*(1.f/128.f))*float(reinterpret_cast<const __half*>(b+d.sv)[shift+c]));
    $|}
    $|// Tensor Core routed MoE w2 (k=1152, n=5120, grid_x=40, grid_y=jobs, grid_z=1, STACK:0).
    $|template<int HB>
    $|__device__ __forceinline__ void mat_moe_hb_impl(
    $|    const char* b,const Matrix* m,const int* u_eid,const int* u_count,
    $|    const int* u_slots,const __half* hx,B* y,const Pair* p){
    $|  (void)p;
    $|  int job=blockIdx.y;
    $|  int e=u_eid[job];
    $|  if(e<0)return;
    $|  Matrix d=m[3*e+2];
    $|  if(d.bits!=HB)return;
    $|  __shared__ int s_ri[8], s_ds[8], s_hs[8];
    $|  int s_cnt=load_members(u_count,u_slots,job,2,s_ri,s_ds,s_hs);
    $|  const auto tr=(const unsigned*)(b+d.tr);
    $|  const auto sv=(const __half*)(b+d.sv);
    $|  dot_mma_grouped<HB,false>(tr,hx,sv,y,nullptr,1152,0,1152,H,H,0,7,0,s_cnt,s_ri,s_ds,s_hs);
    $|}
    $|OP mat_moe_hb5(const char* b,const Matrix* m,const int* ue,const int* um,const int* us,const __half* hx,B* y,const Pair* p){mat_moe_hb_impl<5>(b,m,ue,um,us,hx,y,p);}
    $|OP mat_moe_hb6(const char* b,const Matrix* m,const int* ue,const int* um,const int* us,const __half* hx,B* y,const Pair* p){mat_moe_hb_impl<6>(b,m,ue,um,us,hx,y,p);}
    $|OP mat_moe_hb8(const char* b,const Matrix* m,const int* ue,const int* um,const int* us,const __half* hx,B* y,const Pair* p){mat_moe_hb_impl<8>(b,m,ue,um,us,hx,y,p);}
    $|// Balanced 32-row grouped prefill MoE (0 stack, 0 spills, halves 512-row weight reads).
    $|template<int HB>
    $|__device__ __forceinline__ void mat_moe_prefill_impl(
    $|    const char* b,const Matrix* m,const int* job_eid,const int* job_meta,
    $|    const int* u_slots,const __half* hx,B* y,const Pair* p){
    $|  int job=blockIdx.y;
    $|  int e=job_eid[job];
    $|  if(e<0)return;
    $|  int is_gu=(gridDim.z==2);
    $|  int branch=is_gu?blockIdx.z:2;
    $|  Matrix d=m[3*e+branch];
    $|  if(d.bits!=HB)return;
    $|  int meta=job_meta[job];
    $|  int base=meta>>6, cnt=meta&63;
    $|  int k=is_gu?H:1152, n=is_gu?1152:H, full=is_gu?2304:H;
    $|  int shift=is_gu?(int(p->rank)*1152):0, os=is_gu?14:7;
    $|  const auto tr=(const unsigned*)(b+d.tr);
    $|  const auto sv=(const __half*)(b+d.sv);
    $|  __shared__ int s_ri[32], s_ds[32], s_hs[32];
    $|  if(threadIdx.x<cnt){
    $|    int pick=u_slots[base+threadIdx.x], r=pick/6, j=pick%6;
    $|    int slot=branch<2?2*j+branch:j;
    $|    s_ri[threadIdx.x]=r;s_ds[threadIdx.x]=slot;s_hs[threadIdx.x]=r*(branch<2?14:7)+slot;
    $|  }
    $|  __syncthreads();
    $|  dot_mma_grouped_32<HB>(tr,hx,sv,y,k,n,full,shift,os,cnt,s_ri,s_ds,s_hs);
    $|}
    $|OP mat_moe_prefill_hb5(const char* b,const Matrix* m,const int* ue,const int* um,const int* us,const __half* hx,B* y,const Pair* p){mat_moe_prefill_impl<5>(b,m,ue,um,us,hx,y,p);}
    $|OP mat_moe_prefill_hb6(const char* b,const Matrix* m,const int* ue,const int* um,const int* us,const __half* hx,B* y,const Pair* p){mat_moe_prefill_impl<6>(b,m,ue,um,us,hx,y,p);}
    $|template<int HB,bool Combine=false>
    $|__device__ __forceinline__ void mat_moe_prefill_e4_impl(
    $|    const char* b,const Matrix* m,const int* job_eid,const int* job_meta,
    $|    const int* u_slots,const __half* hx,B* y,const Pair* p,
    $|    const float* prob=nullptr,float* oa_sum=nullptr){
    $|  int job=blockIdx.y;
    $|  int e=job_eid[job];
    $|  if(e<0)return;
    $|  int is_gu=(gridDim.z==2);
    $|  int branch=is_gu?blockIdx.z:2;
    $|  Matrix d=m[3*e+branch];
    $|  if(d.bits!=HB)return;
    $|  int meta=job_meta[job];
    $|  int base=meta>>6, cnt=meta&63;
    $|  int k=is_gu?H:1152, n=is_gu?1152:H, full=is_gu?2304:H;
    $|  int shift=is_gu?(int(p->rank)*1152):0, os=is_gu?14:7;
    $|  const auto tr=(const unsigned*)(b+d.tr);
    $|  const auto sv=(const __half*)(b+d.sv);
    $|  __shared__ int s_ri[32], s_ds[32], s_hs[32];
    $|  if(threadIdx.x<cnt){
    $|    int pick=u_slots[base+threadIdx.x], r=pick/6, j=pick%6;
    $|    int slot=branch<2?2*j+branch:j;
    $|    s_ri[threadIdx.x]=r;s_ds[threadIdx.x]=slot;s_hs[threadIdx.x]=r*(branch<2?14:7)+slot;
    $|  }
    $|  __syncthreads();
    $|  dot_mma_grouped_32<HB,true,Combine>(tr,hx,sv,y,k,n,full,shift,os,cnt,s_ri,s_ds,s_hs,prob,oa_sum);
    $|}
    $|OP mat_moe_prefill_e4_hb5(const char* b,const Matrix* m,const int* ue,const int* um,const int* us,const __half* hx,B* y,const Pair* p){mat_moe_prefill_e4_impl<5,false>(b,m,ue,um,us,hx,y,p);}
    $|OP mat_moe_prefill_e4_hb6(const char* b,const Matrix* m,const int* ue,const int* um,const int* us,const __half* hx,B* y,const Pair* p){mat_moe_prefill_e4_impl<6,false>(b,m,ue,um,us,hx,y,p);}
    $|OP mat_moe_prefill_e4_comb_hb5(const char* b,const Matrix* m,const int* ue,const int* um,const int* us,const __half* hx,const float* prob,float* oa_sum,const Pair* p){mat_moe_prefill_e4_impl<5,true>(b,m,ue,um,us,hx,nullptr,p,prob,oa_sum);}
    $|OP mat_moe_prefill_e4_comb_hb6(const char* b,const Matrix* m,const int* ue,const int* um,const int* us,const __half* hx,const float* prob,float* oa_sum,const Pair* p){mat_moe_prefill_e4_impl<6,true>(b,m,ue,um,us,hx,nullptr,p,prob,oa_sum);}
    $|#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    $|template<int HB,int Tile=32>
    $|__device__ __forceinline__ void mat_moe_prefill_u8_impl(
    $|    const char* b,const Matrix* m,const int* job_eid,const int* job_meta,
    $|    const int* u_slots,const unsigned char* hx_e4,B* y,const Pair* p){
    $|  int job=blockIdx.y;
    $|  int e=job_eid[job];
    $|  if(e<0)return;
    $|  int is_gu=(gridDim.z==2);
    $|  int branch=is_gu?blockIdx.z:2;
    $|  Matrix d=m[3*e+branch];
    $|  if(d.bits!=HB)return;
    $|  int meta=job_meta[job];
    $|  constexpr int count_bits=Tile==64?7:6;
    $|  int base=meta>>count_bits, cnt=meta&((1<<count_bits)-1);
    $|  int k=is_gu?H:1152, n=is_gu?1152:H, full=is_gu?2304:H;
    $|  int shift=is_gu?(int(p->rank)*1152):0, os=is_gu?14:7;
    $|  const auto tr=(const unsigned*)(b+d.tr);
    $|  const auto sv=(const __half*)(b+d.sv);
    $|  __shared__ int s_ri[Tile], s_ds[Tile], s_hs[Tile];
    $|  if(threadIdx.x<cnt){
    $|    int pick=u_slots[base+threadIdx.x], r=pick/6, j=pick%6;
    $|    int slot=is_gu?(2*j+branch):j;
    $|    s_ri[threadIdx.x]=r;s_ds[threadIdx.x]=slot;s_hs[threadIdx.x]=r*(is_gu?12:6)+slot;
    $|  }
    $|  __syncthreads();
    $|  if constexpr(Tile==64){
    $|    if(cnt>32){
    $|      dot_mma_grouped_e4_u8<HB,8>(tr,hx_e4,sv,y,k,n,full,shift,os,cnt,s_ri,s_ds,s_hs);
    $|      return;
    $|    }
    $|  }
    $|  dot_mma_grouped_e4_u8<HB,4>(tr,hx_e4,sv,y,k,n,full,shift,os,cnt,s_ri,s_ds,s_hs);
    $|}
    $|OP mat_moe_prefill64_u8_hb5(const char* b,const Matrix* m,const int* ue,const int* um,const int* us,const unsigned char* hx_e4,B* y,const Pair* p){mat_moe_prefill_u8_impl<5,64>(b,m,ue,um,us,hx_e4,y,p);}
    $|OP mat_moe_prefill64_u8_hb6(const char* b,const Matrix* m,const int* ue,const int* um,const int* us,const unsigned char* hx_e4,B* y,const Pair* p){mat_moe_prefill_u8_impl<6,64>(b,m,ue,um,us,hx_e4,y,p);}
    $|OP mat_moe_prefill_u8_hb5(const char* b,const Matrix* m,const int* ue,const int* um,const int* us,const unsigned char* hx_e4,B* y,const Pair* p){mat_moe_prefill_u8_impl<5>(b,m,ue,um,us,hx_e4,y,p);}
    $|OP mat_moe_prefill_u8_hb6(const char* b,const Matrix* m,const int* ue,const int* um,const int* us,const unsigned char* hx_e4,B* y,const Pair* p){mat_moe_prefill_u8_impl<6>(b,m,ue,um,us,hx_e4,y,p);}
    $|#endif
    $|// Tensor Core 8-row batched shared expert 384 for prefill (grid_y = rows/8).
    $|OP mat_shared_prefill_hb10(const char* b,const Matrix* m,const __half* hx,B* y,const Pair* p){
    $|  int is_gu=(gridDim.z==2);
    $|  int branch=is_gu?blockIdx.z:2;
    $|  Matrix d=m[3*384+branch];
    $|  int k=is_gu?H:1152, n=is_gu?1152:H, full=is_gu?2304:H;
    $|  int shift=is_gu?(int(p->rank)*1152):0, os=is_gu?14:7;
    $|  int ds=is_gu?(12+branch):6;
    $|  int base_r=blockIdx.y*8;
    $|  const auto tr=(const unsigned*)(b+d.tr);
    $|  const auto sv=(const __half*)(b+d.sv)+shift;
    $|  const __half* x=hx+(long long)(base_r*os+ds)*k;
    $|  B* out=y+(long long)(base_r*os+ds)*full+shift;
    $|  dot_mma<10,8,false>(tr,x,sv,out,k,n,os,0,full);
    $|}
    $|// Tensor Core 32-row batched shared expert 384 for wide prefill (grid_y = rows/32).
    $|OP mat_shared_prefill32_hb10(const char* b,const Matrix* m,const __half* hx,B* y,const Pair* p){
    $|  int is_gu=(gridDim.z==2);
    $|  int branch=is_gu?blockIdx.z:2;
    $|  Matrix d=m[3*384+branch];
    $|  int k=is_gu?H:1152, n=is_gu?1152:H, full=is_gu?2304:H;
    $|  int shift=is_gu?(int(p->rank)*1152):0, os=is_gu?14:7;
    $|  int ds=is_gu?(12+branch):6;
    $|  int base_r=blockIdx.y*32;
    $|  const auto tr=(const unsigned*)(b+d.tr);
    $|  const auto sv=(const __half*)(b+d.sv)+shift;
    $|  const __half* x=hx+(long long)(base_r*os+ds)*k;
    $|  B* out=y+(long long)(base_r*os+ds)*full+shift;
    $|  dot_mma_wide<10,4,false>(tr,x,sv,out,k,n,os,0,full);
    $|}
    $|// Tensor Core Split-K shared expert 384 (grid_x=n/128: 9 for w1/w3 Split-K=16, 40 for w2 Split-K=4).
    $|template<int R,int HB>
    $|__device__ __forceinline__ void mat_shared_split_impl(
    $|    const char* b,const Matrix* m,const __half* hx,float* tmp,const Pair* p){
    $|  (void)p;
    $|  int is_gu=(gridDim.z==2);
    $|  int branch=is_gu?blockIdx.z:2;
    $|  Matrix d=m[3*384+branch];
    $|  int s=gridDim.y, part=blockIdx.y;
    $|  int k_full=is_gu?H:1152;
    $|  int n=is_gu?1152:H;
    $|  int k=k_full/s, ks=k*part;
    $|  const auto w=reinterpret_cast<const unsigned*>(b+d.tr)+(long long)ks*n*HB/64;
    $|  int hx_os=is_gu?14:7;
    $|  int hx_s=is_gu?(12+branch):6;
    $|  const __half* x=hx+(long long)hx_s*k_full+ks;
    $|  B* out=reinterpret_cast<B*>(tmp+(long long)(blockIdx.z*s+part)*n);
    $|  int row_step=gridDim.z*s*n;
    $|  dot_mma<HB,R,true>(w,x,nullptr,out,k,n,hx_os*s,0,row_step,n);
    $|}
    $|OP mat_shared_merge(const char* b,const Matrix* m,const float* tmp,B* y,const Pair* p){
    $|  int is_gu=(gridDim.z==2);
    $|  int branch=is_gu?blockIdx.z:2;
    $|  int s=is_gu?16:4;
    $|  int n=is_gu?1152:H;
    $|  int full=is_gu?2304:H;
    $|  int shift=is_gu?(int(p->rank)*1152):0;
    $|  int os=is_gu?14:7;
    $|  int ds=is_gu?(12+branch):6;
    $|  int r=blockIdx.y, c=blockIdx.x*128+threadIdx.x;
    $|  const float* src=tmp+(long long)((r*gridDim.z+blockIdx.z)*s)*n+c;
    $|  float sum=src[0];
    $|  for(int j=1;j<s;j++)sum+=src[(long long)j*n];
    $|  Matrix d=m[3*384+branch];
    $|  __shared__ float scratch[128];
    $|  float v=wht(sum,scratch);
    $|  y[(long long)(r*os+ds)*full+shift+c]=B((v*(1.f/128.f))*float(reinterpret_cast<const __half*>(b+d.sv)[shift+c]));
    $|}
    $|OP mat_shared_1_hb10(const char* b,const Matrix* m,const __half* hx,float* tmp,const Pair* p){mat_shared_split_impl<1,10>(b,m,hx,tmp,p);}
    $|OP mat_shared_2_hb10(const char* b,const Matrix* m,const __half* hx,float* tmp,const Pair* p){mat_shared_split_impl<2,10>(b,m,hx,tmp,p);}
    $|OP mat_shared_3_hb10(const char* b,const Matrix* m,const __half* hx,float* tmp,const Pair* p){mat_shared_split_impl<3,10>(b,m,hx,tmp,p);}
    $|OP mat_shared_4_hb10(const char* b,const Matrix* m,const __half* hx,float* tmp,const Pair* p){mat_shared_split_impl<4,10>(b,m,hx,tmp,p);}
    $|OP mat_shared_5_hb10(const char* b,const Matrix* m,const __half* hx,float* tmp,const Pair* p){mat_shared_split_impl<5,10>(b,m,hx,tmp,p);}
    $|OP mat_shared_6_hb10(const char* b,const Matrix* m,const __half* hx,float* tmp,const Pair* p){mat_shared_split_impl<6,10>(b,m,hx,tmp,p);}
    $|OP mat_shared_5_hb8(const char* b,const Matrix* m,const __half* hx,float* tmp,const Pair* p){mat_shared_split_impl<5,8>(b,m,hx,tmp,p);}
    $|// Fused shared Down Split-K=4 merge + combine_tp (eliminates 40 launches/step & partial[6] DRAM traffic).
    $|OP combine_tp_shared(const char* b,const Matrix* m,const float* sh_tmp,const B* partial,const float* weights,float* y){
    $|  int r=blockIdx.y, c=blockIdx.x*128+threadIdx.x;
    $|  const float* src=sh_tmp+(long long)(r*4)*H+c;
    $|  float sum=src[0]+src[H]+src[2*H]+src[3*H];
    $|  Matrix d=m[3*384+2];
    $|  __shared__ float scratch[128];
    $|  float v=wht(sum,scratch);
    $|  float sh=float(B((v*(1.f/128.f))*float(reinterpret_cast<const __half*>(b+d.sv)[c])));
    $|  partial+=(long long)r*7*H;
    $|  weights+=(long long)r*6;
    $|  #pragma unroll
    $|  for(int j=0;j<6;j++)if(weights[j]!=0.f)sh+=weights[j]*float(partial[j*H+c]);
    $|  y[(long long)r*H+c]=sh;
    $|}
    $|// Fused routed+shared Split-K merge + SwiGLU + w2 WHT input transform (writes FP16 hx directly).
    $|OP mat_gu_merge_swiglu_transform(
    $|    const char* b,const Matrix* m,const int* ids,const float* pbuf,const float* sh_pbuf,__half* hx,const Pair* p){
    $|  int r=blockIdx.y, j=blockIdx.z;
    $|  int e=(j==6)?384:ids[r*6+j];
    $|  if(e<0)return;
    $|  int c=blockIdx.x*128+threadIdx.x;
    $|  int shift=int(p->rank)*1152;
    $|  float g_sum=0.f, u_sum=0.f;
    $|  if(j<6){
    $|    const float* gp=pbuf+(long long)((r*14+j*2)*4)*1152+c;
    $|    const float* up=pbuf+(long long)((r*14+j*2+1)*4)*1152+c;
    $|    g_sum=gp[0]+gp[1152]+gp[2304]+gp[3456];
    $|    u_sum=up[0]+up[1152]+up[2304]+up[3456];
    $|  }else{
    $|    const float* gp=sh_pbuf+(long long)((r*2+0)*16)*1152+c;
    $|    const float* up=sh_pbuf+(long long)((r*2+1)*16)*1152+c;
    $|    #pragma unroll
    $|    for(int s=0;s<16;s++){g_sum+=gp[(long long)s*1152];u_sum+=up[(long long)s*1152];}
    $|  }
    $|  __shared__ float scratch[128];
    $|  Matrix d0=m[3*e+0], d1=m[3*e+1], d2=m[3*e+2];
    $|  float gv=wht(g_sum,scratch);
    $|  float g=fminf(10.f,float(B((gv*(1.f/128.f))*float(reinterpret_cast<const __half*>(b+d0.sv)[shift+c]))));
    $|  float uv=wht(u_sum,scratch);
    $|  float u=fminf(10.f,fmaxf(-10.f,float(B((uv*(1.f/128.f))*float(reinterpret_cast<const __half*>(b+d1.sv)[shift+c])))));
    $|  float a=float(B(g*sig(g)*u));
    $|  float v=a*float(reinterpret_cast<const __half*>(b+d2.su)[shift+c]);
    $|  hx[(long long)(r*7+j)*1152+c]=__float2half_rn(wht(v,scratch));
    $|}
    $|OP swiglu_transform(const char* base,const Matrix* m,const int* ids,const B* gate,float* hx,const int* t){
    $|  __shared__ float tmp[128];
    $|  int slot=blockIdx.y*7+blockIdx.z;
    $|  Matrix d=matrix(m,ids,blockIdx.y);
    $|  if(d.tr<0)return;
    $|  int side=(t[0]>>20)-1;
    $|  int i=blockIdx.x*128+threadIdx.x;
    $|  int gi=side>=0?(side*1152+i):i;
    $|  gate+=slot*4608;const B* up=gate+2304;
    $|  float v=down_input(gate[gi],up[gi],((const __half*)(base+d.su))[gi]);
    $|  hx[slot*(gridDim.x*128)+i]=wht(v,tmp);
    $|}
    $|OP swiglu_transform_h(const char* base,const Matrix* m,const int* ids,const B* gate,__half* hx,const int* t){
    $|  __shared__ float tmp[128];
    $|  int slot=blockIdx.y*7+blockIdx.z;
    $|  Matrix d=matrix(m,ids,blockIdx.y);
    $|  if(d.tr<0)return;
    $|  int side=(t[0]>>20)-1;
    $|  int i=blockIdx.x*128+threadIdx.x;
    $|  int gi=side>=0?(side*1152+i):i;
    $|  gate+=(long long)slot*4608;const B* up=gate+2304;
    $|  float v=down_input(gate[gi],up[gi],((const __half*)(base+d.su))[gi]);
    $|  hx[(long long)slot*(gridDim.x*128)+i]=__float2half_rn(wht(v,tmp));
    $|}
  code
}
