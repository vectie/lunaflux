///|
/// Pure MoonBit AOT CUDA generator for Expert-Grouped Multi-Row MoE verification
/// (`rows = 2..6`). Deduplicates shared expert IDs across the verification batch
/// inside the CUDA Graph (`group_experts`) so each unique routed/shared expert's
/// EXL3 trellis weights are read from DRAM once instead of `rows` times.
fn grouped_moe() -> String {
  let code =
    $|// Group `rows * 6` routed expert assignments + shared expert 384 into unique
    $|// expert jobs with a 6-bit row mask and per-row slot index. Runs inside the
    $|// captured CUDA graph with static grid bounds; unused jobs exit in 1 cycle.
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
    $|  // Shared expert 384 serves all active rows in one read.
    $|  u_eid[u]=384;
    $|  u_mask[u]=(1<<rows)-1;
    $|  for(int r=0;r<rows;r++)u_slots[u*6+r]=6;
    $|  u++;
    $|  for(int k=u;k<cap;k++){u_eid[k]=-1;u_mask[k]=0;}
    $|}
    $|template<int HB>
    $|__device__ __forceinline__ void dot_pair_grouped_1(
    $|    const unsigned* __restrict__ tr,const float* __restrict__ hx,
    $|    const __half* sv,B* y,int k,int n,int full,int shift,
    $|    int r0,int ds0,int hs0,int out_stride,float* col,float* tmp){
    $|  constexpr int words=HB*4;
    $|  const int lane=threadIdx.x&7, tile=blockIdx.x*16+threadIdx.x/8;
    $|  float s0=0.f, s1=0.f;
    $|  const float* hxp=hx+(long long)hs0*k;
    $|  #pragma unroll 4
    $|  for(int i=0;i<(tile<n/16?k:0);i+=16){
    $|    const unsigned* t=tr+((long long)(i/16)*(n/16)+tile)*words;
    $|    int start=lane*HB*16, idx=start>>5;
    $|    unsigned pack[2+(HB+1)/2];
    $|    pack[0]=__ldg(t+(idx?idx-1:words-1));
    $|    #pragma unroll
    $|    for(int b=0;b<(HB+1)/2;b++)pack[b+1]=__ldg(t+idx+b);
    $|    pack[1+(HB+1)/2]=0u;
    $|    #pragma unroll
    $|    for(int u=0;u<16;u++){
    $|      float xv=__ldg(hxp+i+u);
    $|      int p0=((u&6)<<2)+((u&8)>>2)+(u&1);
    $|      int b0=(start&31)+16+(((p0+1)*HB)>>1), a0=b0>>5;
    $|      unsigned st0=__funnelshift_l(pack[a0+1],pack[a0],b0&31)>>16;
    $|      unsigned z0=st0*0x83DCD12Du, h0;
    $|      asm("dp4a.u32.u32 %0, %1, 0x01010101, 1024;" : "=r"(h0) : "r"(z0));
    $|      s0=fmaf(xv,fmaf((float)h0,0.00676727294921875f,-10.3828125f),s0);
    $|      int p1=p0+4;
    $|      int b1=(start&31)+16+(((p1+1)*HB)>>1), a1=b1>>5;
    $|      unsigned st1=__funnelshift_l(pack[a1+1],pack[a1],b1&31)>>16;
    $|      unsigned z1=st1*0x83DCD12Du, h1;
    $|      asm("dp4a.u32.u32 %0, %1, 0x01010101, 1024;" : "=r"(h1) : "r"(z1));
    $|      s1=fmaf(xv,fmaf((float)h1,0.00676727294921875f,-10.3828125f),s1);
    $|    }
    $|  }
    $|  int local=threadIdx.x/8*16+lane;
    $|  col[local]=s0;col[local+8]=s1;__syncthreads();
    $|  B* dst_y=y+(long long)(r0*out_stride+ds0)*full+shift;
    $|  #pragma unroll
    $|  for(int j=0;j<2;j++){
    $|    int o=threadIdx.x+j*128,c=blockIdx.x*256+o;
    $|    if(c>=n)break;
    $|    float v=wht(col[o],tmp);
    $|    dst_y[c]=B((v*(1.f/128.f))*float(__ldg(sv+shift+c)));
    $|  }
    $|}
    $|template<int HB>
    $|__device__ __forceinline__ void dot_pair_grouped_n(
    $|    const unsigned* __restrict__ tr,const float* __restrict__ hx,
    $|    const __half* sv,B* y,int k,int n,int full,int shift,
    $|    int cnt,const int* row_idx,const int* dst_slot,const int* hx_slot,
    $|    int out_stride,float* col,float* tmp){
    $|  constexpr int words=HB*4;
    $|  const int lane=threadIdx.x&7, tile=blockIdx.x*16+threadIdx.x/8;
    $|  float sums[6][2]={};
    $|  #pragma unroll 2
    $|  for(int i=0;i<(tile<n/16?k:0);i+=16){
    $|    const unsigned* t=tr+((long long)(i/16)*(n/16)+tile)*words;
    $|    int start=lane*HB*16, idx=start>>5;
    $|    unsigned pack[2+(HB+1)/2];
    $|    pack[0]=__ldg(t+(idx?idx-1:words-1));
    $|    #pragma unroll
    $|    for(int b=0;b<(HB+1)/2;b++)pack[b+1]=__ldg(t+idx+b);
    $|    pack[1+(HB+1)/2]=0u;
    $|    #pragma unroll
    $|    for(int u=0;u<16;u++){
    $|      int p0=((u&6)<<2)+((u&8)>>2)+(u&1);
    $|      int b0=(start&31)+16+(((p0+1)*HB)>>1), a0=b0>>5;
    $|      unsigned st0=__funnelshift_l(pack[a0+1],pack[a0],b0&31)>>16;
    $|      unsigned z0=st0*0x83DCD12Du, h0;
    $|      asm("dp4a.u32.u32 %0, %1, 0x01010101, 1024;" : "=r"(h0) : "r"(z0));
    $|      float w0=fmaf((float)h0,0.00676727294921875f,-10.3828125f);
    $|      int p1=p0+4;
    $|      int b1=(start&31)+16+(((p1+1)*HB)>>1), a1=b1>>5;
    $|      unsigned st1=__funnelshift_l(pack[a1+1],pack[a1],b1&31)>>16;
    $|      unsigned z1=st1*0x83DCD12Du, h1;
    $|      asm("dp4a.u32.u32 %0, %1, 0x01010101, 1024;" : "=r"(h1) : "r"(z1));
    $|      float w1=fmaf((float)h1,0.00676727294921875f,-10.3828125f);
    $|      for(int m=0;m<cnt;m++){
    $|        float xv=__ldg(hx+(long long)hx_slot[m]*k+i+u);
    $|        sums[m][0]=fmaf(xv,w0,sums[m][0]);
    $|        sums[m][1]=fmaf(xv,w1,sums[m][1]);
    $|      }
    $|    }
    $|  }
    $|  for(int m=0;m<cnt;m++){
    $|    int local=threadIdx.x/8*16+lane;
    $|    col[local]=sums[m][0];col[local+8]=sums[m][1];__syncthreads();
    $|    B* dst_y=y+(long long)(row_idx[m]*out_stride+dst_slot[m])*full+shift;
    $|    #pragma unroll
    $|    for(int j=0;j<2;j++){
    $|      int o=threadIdx.x+j*128,c=blockIdx.x*256+o;
    $|      if(c>=n)break;
    $|      float v=wht(col[o],tmp);
    $|      dst_y[c]=B((v*(1.f/128.f))*float(__ldg(sv+shift+c)));
    $|    }
    $|    __syncthreads();
    $|  }
    $|}
    $|// Batched unique-expert gate/up (gridDim.z == 2: 0=w1, 1=w3) or down (gridDim.z == 1: w2).
    $|OP mat_moe_grouped(
    $|    const char* b,const Matrix* m,const int* u_eid,const int* u_mask,
    $|    const int* u_slots,const float* hx,B* y,const Pair* p){
    $|  __shared__ float col[256], tmp[128];
    $|  int job=blockIdx.y;
    $|  int e=u_eid[job];
    $|  if(e<0)return;
    $|  int mask=u_mask[job];
    $|  int is_gu=(gridDim.z==2);
    $|  int branch=is_gu?blockIdx.z:2;
    $|  Matrix d=m[3*e+branch];
    $|  int ri[6], ds[6], hs[6];
    $|  int cnt=0;
    $|  for(int r=0;r<6;r++){
    $|    if((mask>>r)&1){
    $|      int j=u_slots[job*6+r];
    $|      ri[cnt]=r;
    $|      ds[cnt]=is_gu?(j*2+branch):j;
    $|      hs[cnt]=is_gu?(r*14+j*2+branch):(r*7+j);
    $|      cnt++;
    $|    }
    $|  }
    $|  int k=is_gu?H:1152;
    $|  int n=is_gu?1152:H;
    $|  int full=is_gu?2304:H;
    $|  int shift=is_gu?(int(p->rank)*1152):0;
    $|  int os=is_gu?14:7;
    $|  const auto tr=(const unsigned*)(b+d.tr);
    $|  const auto sv=(const __half*)(b+d.sv);
    $|  if(cnt==1){
    $|    if(d.bits==5)dot_pair_grouped_1<5>(tr,hx,sv,y,k,n,full,shift,ri[0],ds[0],hs[0],os,col,tmp);
    $|    else if(d.bits==6)dot_pair_grouped_1<6>(tr,hx,sv,y,k,n,full,shift,ri[0],ds[0],hs[0],os,col,tmp);
    $|    else if(d.bits==8)dot_pair_grouped_1<8>(tr,hx,sv,y,k,n,full,shift,ri[0],ds[0],hs[0],os,col,tmp);
    $|    else if(d.bits==10)dot_pair_grouped_1<10>(tr,hx,sv,y,k,n,full,shift,ri[0],ds[0],hs[0],os,col,tmp);
    $|    else dot_pair_grouped_1<12>(tr,hx,sv,y,k,n,full,shift,ri[0],ds[0],hs[0],os,col,tmp);
    $|  }else{
    $|    if(d.bits==5)dot_pair_grouped_n<5>(tr,hx,sv,y,k,n,full,shift,cnt,ri,ds,hs,os,col,tmp);
    $|    else if(d.bits==6)dot_pair_grouped_n<6>(tr,hx,sv,y,k,n,full,shift,cnt,ri,ds,hs,os,col,tmp);
    $|    else if(d.bits==8)dot_pair_grouped_n<8>(tr,hx,sv,y,k,n,full,shift,cnt,ri,ds,hs,os,col,tmp);
    $|    else if(d.bits==10)dot_pair_grouped_n<10>(tr,hx,sv,y,k,n,full,shift,cnt,ri,ds,hs,os,col,tmp);
    $|    else dot_pair_grouped_n<12>(tr,hx,sv,y,k,n,full,shift,cnt,ri,ds,hs,os,col,tmp);
    $|  }
    $|}
  code
}
