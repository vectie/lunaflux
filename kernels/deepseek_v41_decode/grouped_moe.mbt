///|
/// Pure MoonBit AOT CUDA generator for Expert-Grouped Multi-Row MoE verification
/// (`rows = 2..6`) and 8-row grouped prefill (`rows = 8, 32`).
/// Uses Blackwell Tensor Core `dot_mma_grouped` (`m16n8k16`) with `__shared__`
/// job tables (`STACK:0`) and 2-tile coalesced `uint4` prefetch.
fn grouped_moe() -> String {
  let code =
    $|OP group_experts(const int* ids,int* u_eid,int* u_mask,int* u_slots,const int* tok){
    $|  if(threadIdx.x)return;
    $|  int rows=tok[3];
    $|  int cap=rows*6+1;
    $|  int u=0;
    $|  for(int r=0;r<rows;r++){
    $|    for(int j=0;j<6;j++){
    $|      int e=ids[r*6+j];
    $|      if(e<0)continue;
    $|      int found=-1;
    $|      for(int k=0;k<u;k++){if(u_eid[k]==e){found=k;break;}}
    $|      if(found<0){
    $|        found=u++;
    $|        u_eid[found]=e;
    $|        u_mask[found]=0;
    $|        for(int q=0;q<6;q++)u_slots[found*6+q]=-1;
    $|      }
    $|      u_mask[found]|=(1<<r);
    $|      u_slots[found*6+r]=j;
    $|    }
    $|  }
    $|  for(int k=u;k<cap;k++){u_eid[k]=-1;u_mask[k]=0;}
    $|}
    $|// Group each 8-row prefill block (blockIdx.y = 0..rows/8-1) into up to 48 unique experts.
    $|OP group_experts_8(const int* ids,int* u_eid,int* u_mask,int* u_slots){
    $|  if(threadIdx.x)return;
    $|  int blk=blockIdx.y;
    $|  int base_r=blk*8;
    $|  int base_u=blk*48;
    $|  int u=0;
    $|  for(int r=0;r<8;r++){
    $|    for(int j=0;j<6;j++){
    $|      int e=ids[(base_r+r)*6+j];
    $|      if(e<0)continue;
    $|      int found=-1;
    $|      for(int k=0;k<u;k++){if(u_eid[base_u+k]==e){found=k;break;}}
    $|      if(found<0){
    $|        found=u++;
    $|        u_eid[base_u+found]=e;
    $|        u_mask[base_u+found]=0;
    $|        for(int q=0;q<8;q++)u_slots[(base_u+found)*8+q]=-1;
    $|      }
    $|      u_mask[base_u+found]|=(1<<r);
    $|      u_slots[(base_u+found)*8+r]=j;
    $|    }
    $|  }
    $|  for(int k=u;k<48;k++){u_eid[base_u+k]=-1;u_mask[base_u+k]=0;}
    $|}
    $|// Tensor Core Split-K = 4 routed MoE w1/w3 (grid_x=9, grid_y=jobs*4, grid_z=2, STACK:0).
    $|template<int HB>
    $|__device__ __forceinline__ void mat_moe_gu_split_impl(
    $|    const char* b,const Matrix* m,const int* u_eid,const int* u_mask,
    $|    const int* u_slots,const float* hx,float* pbuf){
    $|  int job=blockIdx.y>>2, part=blockIdx.y&3;
    $|  int e=u_eid[job];
    $|  if(e<0)return;
    $|  int branch=blockIdx.z;
    $|  Matrix d=m[3*e+branch];
    $|  if(d.bits!=HB)return;
    $|  __shared__ int s_ri[8], s_ds[8], s_hs[8], s_cnt;
    $|  if(!threadIdx.x){
    $|    int mask=u_mask[job], c=0;
    $|    for(int r=0;r<6;r++){
    $|      if((mask>>r)&1){
    $|        int j=u_slots[job*6+r];
    $|        s_ri[c]=r; s_ds[c]=j*2+branch; s_hs[c]=r*14+s_ds[c];
    $|        c++;
    $|      }
    $|    }
    $|    s_cnt=c;
    $|  }
    $|  __syncthreads();
    $|  int k=H/4, ks=k*part;
    $|  const auto tr=reinterpret_cast<const unsigned*>(b+d.tr)+(long long)ks*1152*HB/64;
    $|  dot_mma_grouped<HB,true>(tr,hx,nullptr,nullptr,pbuf,H,ks,k,1152,2304,0,14,part,s_cnt,s_ri,s_ds,s_hs);
    $|}
    $|OP mat_moe_gu_hb5(const char* b,const Matrix* m,const int* ue,const int* um,const int* us,const float* hx,float* pbuf){mat_moe_gu_split_impl<5>(b,m,ue,um,us,hx,pbuf);}
    $|OP mat_moe_gu_hb6(const char* b,const Matrix* m,const int* ue,const int* um,const int* us,const float* hx,float* pbuf){mat_moe_gu_split_impl<6>(b,m,ue,um,us,hx,pbuf);}
    $|OP mat_moe_gu_hb8(const char* b,const Matrix* m,const int* ue,const int* um,const int* us,const float* hx,float* pbuf){mat_moe_gu_split_impl<8>(b,m,ue,um,us,hx,pbuf);}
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
    $|    const char* b,const Matrix* m,const int* u_eid,const int* u_mask,
    $|    const int* u_slots,const float* hx,B* y,const Pair* p){
    $|  (void)p;
    $|  int job=blockIdx.y;
    $|  int e=u_eid[job];
    $|  if(e<0)return;
    $|  Matrix d=m[3*e+2];
    $|  if(d.bits!=HB)return;
    $|  __shared__ int s_ri[8], s_ds[8], s_hs[8], s_cnt;
    $|  if(!threadIdx.x){
    $|    int mask=u_mask[job], c=0;
    $|    for(int r=0;r<6;r++){
    $|      if((mask>>r)&1){
    $|        int j=u_slots[job*6+r];
    $|        s_ri[c]=r; s_ds[c]=j; s_hs[c]=r*7+j;
    $|        c++;
    $|      }
    $|    }
    $|    s_cnt=c;
    $|  }
    $|  __syncthreads();
    $|  const auto tr=(const unsigned*)(b+d.tr);
    $|  const auto sv=(const __half*)(b+d.sv);
    $|  dot_mma_grouped<HB,false>(tr,hx,sv,y,nullptr,1152,0,1152,H,H,0,7,0,s_cnt,s_ri,s_ds,s_hs);
    $|}
    $|OP mat_moe_hb5(const char* b,const Matrix* m,const int* ue,const int* um,const int* us,const float* hx,B* y,const Pair* p){mat_moe_hb_impl<5>(b,m,ue,um,us,hx,y,p);}
    $|OP mat_moe_hb6(const char* b,const Matrix* m,const int* ue,const int* um,const int* us,const float* hx,B* y,const Pair* p){mat_moe_hb_impl<6>(b,m,ue,um,us,hx,y,p);}
    $|OP mat_moe_hb8(const char* b,const Matrix* m,const int* ue,const int* um,const int* us,const float* hx,B* y,const Pair* p){mat_moe_hb_impl<8>(b,m,ue,um,us,hx,y,p);}
    $|// Tensor Core 8-row grouped prefill MoE (grid_z==2: w1/w3 grid_x=9; grid_z==1: w2 grid_x=40).
    $|template<int HB>
    $|__device__ __forceinline__ void mat_moe_prefill_impl(
    $|    const char* b,const Matrix* m,const int* u_eid,const int* u_mask,
    $|    const int* u_slots,const float* hx,B* y,const Pair* p){
    $|  int job=blockIdx.y;
    $|  int e=u_eid[job];
    $|  if(e<0)return;
    $|  int is_gu=(gridDim.z==2);
    $|  int branch=is_gu?blockIdx.z:2;
    $|  Matrix d=m[3*e+branch];
    $|  if(d.bits!=HB)return;
    $|  int base_r=(job/48)*8;
    $|  __shared__ int s_ri[8], s_ds[8], s_hs[8], s_cnt;
    $|  if(!threadIdx.x){
    $|    int mask=u_mask[job], c=0;
    $|    for(int r=0;r<8;r++){
    $|      if((mask>>r)&1){
    $|        int j=u_slots[job*8+r];
    $|        int gr=base_r+r;
    $|        s_ri[c]=gr;
    $|        s_ds[c]=is_gu?(j*2+branch):j;
    $|        s_hs[c]=is_gu?(gr*14+s_ds[c]):(gr*7+j);
    $|        c++;
    $|      }
    $|    }
    $|    s_cnt=c;
    $|  }
    $|  __syncthreads();
    $|  int k=is_gu?H:1152, n=is_gu?1152:H, full=is_gu?2304:H;
    $|  int shift=is_gu?(int(p->rank)*1152):0, os=is_gu?14:7;
    $|  const auto tr=(const unsigned*)(b+d.tr);
    $|  const auto sv=(const __half*)(b+d.sv);
    $|  dot_mma_grouped<HB,false>(tr,hx,sv,y,nullptr,k,0,k,n,full,shift,os,0,s_cnt,s_ri,s_ds,s_hs);
    $|}
    $|OP mat_moe_prefill_hb5(const char* b,const Matrix* m,const int* ue,const int* um,const int* us,const float* hx,B* y,const Pair* p){mat_moe_prefill_impl<5>(b,m,ue,um,us,hx,y,p);}
    $|OP mat_moe_prefill_hb6(const char* b,const Matrix* m,const int* ue,const int* um,const int* us,const float* hx,B* y,const Pair* p){mat_moe_prefill_impl<6>(b,m,ue,um,us,hx,y,p);}
    $|// Tensor Core 8-row batched shared expert 384 for prefill (grid_y = rows/8).
    $|OP mat_shared_prefill_hb10(const char* b,const Matrix* m,const float* hx,B* y,const Pair* p){
    $|  int is_gu=(gridDim.z==2);
    $|  int branch=is_gu?blockIdx.z:2;
    $|  Matrix d=m[3*384+branch];
    $|  int k=is_gu?H:1152, n=is_gu?1152:H, full=is_gu?2304:H;
    $|  int shift=is_gu?(int(p->rank)*1152):0, os=is_gu?14:7;
    $|  int ds=is_gu?(12+branch):6;
    $|  int base_r=blockIdx.y*8;
    $|  const auto tr=(const unsigned*)(b+d.tr);
    $|  const auto sv=(const __half*)(b+d.sv)+shift;
    $|  const float* x=hx+(long long)(base_r*os+ds)*k;
    $|  B* out=y+(long long)(base_r*os+ds)*full+shift;
    $|  dot_mma<10,8,false>(tr,x,sv,out,k,n,os,0,full);
    $|}
    $|// Tensor Core Split-K shared expert 384 (grid_x=n/128: 9 for w1/w3 Split-K=16, 40 for w2 Split-K=4).
    $|template<int R,int HB>
    $|__device__ __forceinline__ void mat_shared_split_impl(
    $|    const char* b,const Matrix* m,const float* hx,float* tmp,const Pair* p){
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
    $|  const float* x=hx+(long long)hx_s*k_full+ks;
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
    $|OP mat_shared_2_hb10(const char* b,const Matrix* m,const float* hx,float* tmp,const Pair* p){mat_shared_split_impl<2,10>(b,m,hx,tmp,p);}
    $|OP mat_shared_3_hb10(const char* b,const Matrix* m,const float* hx,float* tmp,const Pair* p){mat_shared_split_impl<3,10>(b,m,hx,tmp,p);}
    $|OP mat_shared_4_hb10(const char* b,const Matrix* m,const float* hx,float* tmp,const Pair* p){mat_shared_split_impl<4,10>(b,m,hx,tmp,p);}
    $|OP mat_shared_5_hb10(const char* b,const Matrix* m,const float* hx,float* tmp,const Pair* p){mat_shared_split_impl<5,10>(b,m,hx,tmp,p);}
    $|OP mat_shared_6_hb10(const char* b,const Matrix* m,const float* hx,float* tmp,const Pair* p){mat_shared_split_impl<6,10>(b,m,hx,tmp,p);}
    $|OP mat_shared_5_hb8(const char* b,const Matrix* m,const float* hx,float* tmp,const Pair* p){mat_shared_split_impl<5,8>(b,m,hx,tmp,p);}
    $|// Fused routed+shared Split-K merge + SwiGLU + w2 WHT input transform (eliminates gu DRAM round-trip & 80 launches/step).
    $|OP mat_gu_merge_swiglu_transform(
    $|    const char* b,const Matrix* m,const int* ids,const float* pbuf,const float* sh_pbuf,float* hx,const Pair* p){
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
    $|  hx[(long long)(r*7+j)*1152+c]=wht(v,scratch);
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
    $|  float g=fminf(10.f,float(gate[gi]));
    $|  float a=float(B(g*sig(g)*fminf(10.f,fmaxf(-10.f,float(up[gi])))));
    $|  int su_off=side>=0?(side*1152):0;
    $|  float v=a*float(((const __half*)(base+d.su))[su_off+i]);
    $|  hx[slot*(gridDim.x*128)+i]=wht(v,tmp);
    $|}
  code
}
