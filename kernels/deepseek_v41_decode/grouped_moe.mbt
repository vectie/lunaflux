///|
/// Pure MoonBit AOT CUDA generator for Expert-Grouped Multi-Row MoE verification
/// (`rows = 2..6`). Uses Blackwell Tensor Core `dot_mma_grouped` (`m16n8k16`)
/// with 128-bit `uint4` sub-warp tile loads + Split-K = 4 on `w1/w3` and
/// dedicated Split-K shared expert (`mat_shared_{R}_hb{10,8}` + `mat_shared_merge`).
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
    $|// Tensor Core Split-K = 4 routed MoE w1/w3 (grid_x=9, grid_y=jobs*4, grid_z=2).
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
    $|  int mask=u_mask[job];
    $|  int ri[6], ds[6], hs[6], cnt=0;
    $|  for(int r=0;r<6;r++){
    $|    if((mask>>r)&1){
    $|      int j=u_slots[job*6+r];
    $|      ri[cnt]=r; ds[cnt]=j*2+branch; hs[cnt]=r*14+ds[cnt];
    $|      cnt++;
    $|    }
    $|  }
    $|  int k=H/4, ks=k*part;
    $|  const auto tr=reinterpret_cast<const unsigned*>(b+d.tr)+(long long)ks*1152*HB/64;
    $|  dot_mma_grouped<HB,true>(tr,hx,nullptr,nullptr,pbuf,H,ks,k,1152,2304,0,14,part,cnt,ri,ds,hs);
    $|}
    $|OP mat_moe_gu_hb5(const char* b,const Matrix* m,const int* ue,const int* um,const int* us,const float* hx,float* pbuf){mat_moe_gu_split_impl<5>(b,m,ue,um,us,hx,pbuf);}
    $|OP mat_moe_gu_hb6(const char* b,const Matrix* m,const int* ue,const int* um,const int* us,const float* hx,float* pbuf){mat_moe_gu_split_impl<6>(b,m,ue,um,us,hx,pbuf);}
    $|OP mat_moe_gu_hb8(const char* b,const Matrix* m,const int* ue,const int* um,const int* us,const float* hx,float* pbuf){mat_moe_gu_split_impl<8>(b,m,ue,um,us,hx,pbuf);}
    $|// Merge 4 Split-K partials for routed experts (grid_x=9, grid_y=rows, grid_z=12 -> slots 0..11).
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
    $|// Tensor Core routed MoE w2 (k=1152, n=5120, grid_x=40, grid_y=jobs, grid_z=1).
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
    $|  int mask=u_mask[job];
    $|  int ri[6], ds[6], hs[6], cnt=0;
    $|  for(int r=0;r<6;r++){
    $|    if((mask>>r)&1){
    $|      int j=u_slots[job*6+r];
    $|      ri[cnt]=r; ds[cnt]=j; hs[cnt]=r*7+j;
    $|      cnt++;
    $|    }
    $|  }
    $|  const auto tr=(const unsigned*)(b+d.tr);
    $|  const auto sv=(const __half*)(b+d.sv);
    $|  dot_mma_grouped<HB,false>(tr,hx,sv,y,nullptr,1152,0,1152,H,H,0,7,0,cnt,ri,ds,hs);
    $|}
    $|OP mat_moe_hb5(const char* b,const Matrix* m,const int* ue,const int* um,const int* us,const float* hx,B* y,const Pair* p){mat_moe_hb_impl<5>(b,m,ue,um,us,hx,y,p);}
    $|OP mat_moe_hb6(const char* b,const Matrix* m,const int* ue,const int* um,const int* us,const float* hx,B* y,const Pair* p){mat_moe_hb_impl<6>(b,m,ue,um,us,hx,y,p);}
    $|OP mat_moe_hb8(const char* b,const Matrix* m,const int* ue,const int* um,const int* us,const float* hx,B* y,const Pair* p){mat_moe_hb_impl<8>(b,m,ue,um,us,hx,y,p);}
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
