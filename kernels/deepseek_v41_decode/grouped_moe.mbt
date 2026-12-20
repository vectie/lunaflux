///|
/// Pure MoonBit AOT CUDA generator for Expert-Grouped Multi-Row MoE verification
/// (`rows = 2..6`). Deduplicates shared expert IDs across the verification batch
/// inside the CUDA Graph (`group_experts`) so each unique routed expert's EXL3
/// trellis weights are read from DRAM once instead of `rows` times.
///
/// Uses 128-bit `uint4` coalesced sub-warp tile loads + Split-K = 4 on `w1/w3`
/// (`mat_moe_gu_hb{5,6,8}` + `mat_moe_gu_merge`) and dedicated Split-K shared
/// expert (`mat_shared_{R}_hb{10,8}` + `mat_shared_merge`).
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
    $|template<int HB,bool Partial=false>
    $|__device__ __forceinline__ void dot_g1(
    $|    const unsigned* __restrict__ tr,const float* __restrict__ hxp,
    $|    const __half* sv,B* dst_y,float* dst_p,int k,int n,int shift,float* col,float* tmp,unsigned sm_tile[][HB*4]){
    $|  constexpr int words=HB*4;
    $|  const int lane=threadIdx.x&7, sw=threadIdx.x>>3, tile=blockIdx.x*16+sw;
    $|  float s0=0.f, s1=0.f;
    $|  #pragma unroll 2
    $|  for(int i=0;i<(tile<n/16?k:0);i+=16){
    $|    const unsigned* t=tr+((long long)(i/16)*(n/16)+tile)*words;
    $|    const uint4* tv=reinterpret_cast<const uint4*>(t);
    $|    uint4* sm=reinterpret_cast<uint4*>(sm_tile[sw]);
    $|    if(lane<HB)sm[lane]=__ldg(tv+lane);
    $|    if constexpr(HB>8){if(lane+8<HB)sm[lane+8]=__ldg(tv+lane+8);}
    $|    __syncwarp();
    $|    const unsigned* ts=sm_tile[sw];
    $|    int start=lane*HB*16, idx=start>>5;
    $|    unsigned pack[2+(HB+1)/2];
    $|    pack[0]=ts[idx?idx-1:words-1];
    $|    #pragma unroll
    $|    for(int b=0;b<(HB+1)/2;b++)pack[b+1]=ts[idx+b];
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
    $|  int local=sw*16+lane;
    $|  col[local]=s0;col[local+8]=s1;__syncthreads();
    $|  if constexpr(Partial){
    $|    int c=blockIdx.x*256+threadIdx.x;
    $|    if(c<n)dst_p[c]=col[threadIdx.x];
    $|    if(c+128<n)dst_p[c+128]=col[threadIdx.x+128];
    $|  }else{
    $|    #pragma unroll
    $|    for(int j=0;j<2;j++){
    $|      int o=threadIdx.x+j*128,c=blockIdx.x*256+o;
    $|      if(c>=n)break;
    $|      float v=wht(col[o],tmp);
    $|      dst_y[c]=B((v*(1.f/128.f))*float(__ldg(sv+shift+c)));
    $|    }
    $|  }
    $|}
    $|template<int HB,bool Partial=false>
    $|__device__ __forceinline__ void dot_gn(
    $|    const unsigned* __restrict__ tr,const float* __restrict__ hx,
    $|    const __half* sv,B* y,float* pbuf,int k_full,int ks,int k,int n,int full,int shift,int os,int part,
    $|    int cnt,int r0,int r1,int r2,int r3,int r4,int r5,
    $|    int d0,int d1,int d2,int d3,int d4,int d5,
    $|    int h0,int h1,int h2,int h3,int h4,int h5,
    $|    float* col,float* tmp,unsigned sm_tile[][HB*4]){
    $|  constexpr int words=HB*4;
    $|  const int lane=threadIdx.x&7, sw=threadIdx.x>>3, tile=blockIdx.x*16+sw;
    $|  float a0=0.f,b0=0.f,a1=0.f,b1=0.f,a2=0.f,b2=0.f,a3=0.f,b3=0.f,a4=0.f,b4=0.f,a5=0.f,b5=0.f;
    $|  const float* x0=hx+(long long)h0*k_full+ks;
    $|  const float* x1=hx+(long long)h1*k_full+ks;
    $|  const float* x2=hx+(long long)h2*k_full+ks;
    $|  const float* x3=hx+(long long)h3*k_full+ks;
    $|  const float* x4=hx+(long long)h4*k_full+ks;
    $|  const float* x5=hx+(long long)h5*k_full+ks;
    $|  #pragma unroll 2
    $|  for(int i=0;i<(tile<n/16?k:0);i+=16){
    $|    const unsigned* t=tr+((long long)(i/16)*(n/16)+tile)*words;
    $|    const uint4* tv=reinterpret_cast<const uint4*>(t);
    $|    uint4* sm=reinterpret_cast<uint4*>(sm_tile[sw]);
    $|    if(lane<HB)sm[lane]=__ldg(tv+lane);
    $|    if constexpr(HB>8){if(lane+8<HB)sm[lane+8]=__ldg(tv+lane+8);}
    $|    __syncwarp();
    $|    const unsigned* ts=sm_tile[sw];
    $|    int start=lane*HB*16, idx=start>>5;
    $|    unsigned pack[2+(HB+1)/2];
    $|    pack[0]=ts[idx?idx-1:words-1];
    $|    #pragma unroll
    $|    for(int b=0;b<(HB+1)/2;b++)pack[b+1]=ts[idx+b];
    $|    pack[1+(HB+1)/2]=0u;
    $|    #pragma unroll
    $|    for(int u=0;u<16;u++){
    $|      int p0=((u&6)<<2)+((u&8)>>2)+(u&1);
    $|      int bit0=(start&31)+16+(((p0+1)*HB)>>1), idx0=bit0>>5;
    $|      unsigned st0=__funnelshift_l(pack[idx0+1],pack[idx0],bit0&31)>>16;
    $|      unsigned z0=st0*0x83DCD12Du, q0;
    $|      asm("dp4a.u32.u32 %0, %1, 0x01010101, 1024;" : "=r"(q0) : "r"(z0));
    $|      float w0=fmaf((float)q0,0.00676727294921875f,-10.3828125f);
    $|      int p1=p0+4;
    $|      int bit1=(start&31)+16+(((p1+1)*HB)>>1), idx1=bit1>>5;
    $|      unsigned st1=__funnelshift_l(pack[idx1+1],pack[idx1],bit1&31)>>16;
    $|      unsigned z1=st1*0x83DCD12Du, q1;
    $|      asm("dp4a.u32.u32 %0, %1, 0x01010101, 1024;" : "=r"(q1) : "r"(z1));
    $|      float w1=fmaf((float)q1,0.00676727294921875f,-10.3828125f);
    $|      float v0=__ldg(x0+i+u); a0=fmaf(v0,w0,a0); b0=fmaf(v0,w1,b0);
    $|      float v1=__ldg(x1+i+u); a1=fmaf(v1,w0,a1); b1=fmaf(v1,w1,b1);
    $|      if(cnt>2){float v2=__ldg(x2+i+u); a2=fmaf(v2,w0,a2); b2=fmaf(v2,w1,b2);}
    $|      if(cnt>3){float v3=__ldg(x3+i+u); a3=fmaf(v3,w0,a3); b3=fmaf(v3,w1,b3);}
    $|      if(cnt>4){float v4=__ldg(x4+i+u); a4=fmaf(v4,w0,a4); b4=fmaf(v4,w1,b4);}
    $|      if(cnt>5){float v5=__ldg(x5+i+u); a5=fmaf(v5,w0,a5); b5=fmaf(v5,w1,b5);}
    $|    }
    $|  }
    $|  auto emit=[&](float s0,float s1,int r,int ds){
    $|    int local=sw*16+lane;
    $|    col[local]=s0;col[local+8]=s1;__syncthreads();
    $|    if constexpr(Partial){
    $|      float* dst_p=pbuf+(long long)((r*14+ds)*4+part)*1152;
    $|      int c=blockIdx.x*256+threadIdx.x;
    $|      if(c<n)dst_p[c]=col[threadIdx.x];
    $|      if(c+128<n)dst_p[c+128]=col[threadIdx.x+128];
    $|    }else{
    $|      B* dst_y=y+(long long)(r*os+ds)*full+shift;
    $|      #pragma unroll
    $|      for(int j=0;j<2;j++){
    $|        int o=threadIdx.x+j*128,c=blockIdx.x*256+o;
    $|        if(c>=n)break;
    $|        float v=wht(col[o],tmp);
    $|        dst_y[c]=B((v*(1.f/128.f))*float(__ldg(sv+shift+c)));
    $|      }
    $|    }
    $|    __syncthreads();
    $|  };
    $|  emit(a0,b0,r0,d0);
    $|  emit(a1,b1,r1,d1);
    $|  if(cnt>2)emit(a2,b2,r2,d2);
    $|  if(cnt>3)emit(a3,b3,r3,d3);
    $|  if(cnt>4)emit(a4,b4,r4,d4);
    $|  if(cnt>5)emit(a5,b5,r5,d5);
    $|}
    $|// Split-K = 4 routed MoE w1/w3 (grid_x=5, grid_y=jobs*4, grid_z=2) -> FP32 partials in split.
    $|template<int HB>
    $|__device__ __forceinline__ void mat_moe_gu_split_impl(
    $|    const char* b,const Matrix* m,const int* u_eid,const int* u_mask,
    $|    const int* u_slots,const float* hx,float* pbuf){
    $|  __shared__ float col[256], tmp[128];
    $|  __shared__ unsigned sm_tile[16][HB*4];
    $|  int job=blockIdx.y>>2, part=blockIdx.y&3;
    $|  int e=u_eid[job];
    $|  if(e<0)return;
    $|  int branch=blockIdx.z;
    $|  Matrix d=m[3*e+branch];
    $|  if(d.bits!=HB)return;
    $|  int mask=u_mask[job], cnt=__popc(mask);
    $|  int k=H/4, ks=k*part;
    $|  const auto tr=reinterpret_cast<const unsigned*>(b+d.tr)+(long long)ks*1152*HB/64;
    $|  if(cnt==1){
    $|    int r=__ffs(mask)-1;
    $|    int j=u_slots[job*6+r];
    $|    int ds=j*2+branch;
    $|    int hs=r*14+ds;
    $|    float* dst_p=pbuf+(long long)((r*14+ds)*4+part)*1152;
    $|    dot_g1<HB,true>(tr,hx+(long long)hs*H+ks,nullptr,nullptr,dst_p,k,1152,0,col,tmp,sm_tile);
    $|    return;
    $|  }
    $|  int r0=0,r1=0,r2=0,r3=0,r4=0,r5=0,d0=0,d1=0,d2=0,d3=0,d4=0,d5=0,h0=0,h1=0,h2=0,h3=0,h4=0,h5=0,c=0;
    $|  for(int r=0;r<6;r++){
    $|    if((mask>>r)&1){
    $|      int j=u_slots[job*6+r];
    $|      int ds=j*2+branch, hs=r*14+ds;
    $|      if(c==0){r0=r;d0=ds;h0=hs;}else if(c==1){r1=r;d1=ds;h1=hs;}
    $|      else if(c==2){r2=r;d2=ds;h2=hs;}else if(c==3){r3=r;d3=ds;h3=hs;}
    $|      else if(c==4){r4=r;d4=ds;h4=hs;}else {r5=r;d5=ds;h5=hs;}
    $|      c++;
    $|    }
    $|  }
    $|  dot_gn<HB,true>(tr,hx,nullptr,nullptr,pbuf,H,ks,k,1152,2304,0,14,part,cnt,r0,r1,r2,r3,r4,r5,d0,d1,d2,d3,d4,d5,h0,h1,h2,h3,h4,h5,col,tmp,sm_tile);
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
    $|// Unsplit routed MoE w2 (k=1152, n=5120, grid_x=20 already saturates SMs) with uint4 loads.
    $|template<int HB>
    $|__device__ __forceinline__ void mat_moe_hb_impl(
    $|    const char* b,const Matrix* m,const int* u_eid,const int* u_mask,
    $|    const int* u_slots,const float* hx,B* y,const Pair* p){
    $|  __shared__ float col[256], tmp[128];
    $|  __shared__ unsigned sm_tile[16][HB*4];
    $|  int job=blockIdx.y;
    $|  int e=u_eid[job];
    $|  if(e<0)return;
    $|  int is_gu=(gridDim.z==2);
    $|  int branch=is_gu?blockIdx.z:2;
    $|  Matrix d=m[3*e+branch];
    $|  if(d.bits!=HB)return;
    $|  int mask=u_mask[job];
    $|  int cnt=__popc(mask);
    $|  int k=is_gu?H:1152;
    $|  int n=is_gu?1152:H;
    $|  int full=is_gu?2304:H;
    $|  int shift=is_gu?(int(p->rank)*1152):0;
    $|  int os=is_gu?14:7;
    $|  const auto tr=(const unsigned*)(b+d.tr);
    $|  const auto sv=(const __half*)(b+d.sv);
    $|  if(cnt==1){
    $|    int r=__ffs(mask)-1;
    $|    int j=u_slots[job*6+r];
    $|    int ds=is_gu?(j*2+branch):j;
    $|    int hs=is_gu?(r*14+j*2+branch):(r*7+j);
    $|    const float* hxp=hx+(long long)hs*k;
    $|    B* dst_y=y+(long long)(r*os+ds)*full+shift;
    $|    dot_g1<HB,false>(tr,hxp,sv,dst_y,nullptr,k,n,shift,col,tmp,sm_tile);
    $|    return;
    $|  }
    $|  int r0=0,r1=0,r2=0,r3=0,r4=0,r5=0,d0=0,d1=0,d2=0,d3=0,d4=0,d5=0,h0=0,h1=0,h2=0,h3=0,h4=0,h5=0,c=0;
    $|  for(int r=0;r<6;r++){
    $|    if((mask>>r)&1){
    $|      int j=u_slots[job*6+r];
    $|      int ds=is_gu?(j*2+branch):j;
    $|      int hs=is_gu?(r*14+j*2+branch):(r*7+j);
    $|      if(c==0){r0=r;d0=ds;h0=hs;}else if(c==1){r1=r;d1=ds;h1=hs;}
    $|      else if(c==2){r2=r;d2=ds;h2=hs;}else if(c==3){r3=r;d3=ds;h3=hs;}
    $|      else if(c==4){r4=r;d4=ds;h4=hs;}else {r5=r;d5=ds;h5=hs;}
    $|      c++;
    $|    }
    $|  }
    $|  dot_gn<HB,false>(tr,hx,sv,y,nullptr,k,0,k,n,full,shift,os,0,cnt,r0,r1,r2,r3,r4,r5,d0,d1,d2,d3,d4,d5,h0,h1,h2,h3,h4,h5,col,tmp,sm_tile);
    $|}
    $|OP mat_moe_hb5(const char* b,const Matrix* m,const int* ue,const int* um,const int* us,const float* hx,B* y,const Pair* p){mat_moe_hb_impl<5>(b,m,ue,um,us,hx,y,p);}
    $|OP mat_moe_hb6(const char* b,const Matrix* m,const int* ue,const int* um,const int* us,const float* hx,B* y,const Pair* p){mat_moe_hb_impl<6>(b,m,ue,um,us,hx,y,p);}
    $|OP mat_moe_hb8(const char* b,const Matrix* m,const int* ue,const int* um,const int* us,const float* hx,B* y,const Pair* p){mat_moe_hb_impl<8>(b,m,ue,um,us,hx,y,p);}
    $|// Split-K shared expert 384 (gridDim.z==2: w1/w3 with Split-K=16; gridDim.z==1: w2 with Split-K=4).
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
    $|  dot_pair<HB,R,true>(w,x,nullptr,out,k,n,hx_os*s,0,row_step,n);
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
