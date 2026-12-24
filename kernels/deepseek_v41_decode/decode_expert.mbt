///|
/// Grouped Gate/Up and Down both have an even number of 16-column
/// K steps (80 and 72). Neither the tile order nor the math changes.
fn decode_expert() -> String {
  let code =
    $|// Tensor Core grouped MoE dot product for 1..8 active rows using the same packet layout as dense projections.
    $|template<int HB,bool Partial=false>
    $|__device__ __forceinline__ void dot_mma_grouped(
    $|    const unsigned* __restrict__ tr,const __half* __restrict__ hx,
    $|    const __half* sv,B* y,float* pbuf,int k_full,int ks,int k,int n,int full,int shift,int os,int part,
    $|    int cnt,const int* s_ri,const int* s_ds,const int* s_hs){
    $|  const int warp=threadIdx.x>>5, wtid=threadIdx.x&31;
    $|  const int gid=wtid>>2, tig=wtid&3;
    $|  __shared__ float out_s[8][128];
    $|  float d[2][4]={};
    $|  const int base_tile=blockIdx.x*8+warp*2;
    $|  const int nt=n/16, kt=k>>4;
    $|  const __half* hxp=(gid<cnt)?(hx+(long long)s_hs[gid]*k_full+ks):nullptr;
    $|  prefetch_dot<HB,2,false>(tr+base_tile*(HB*4),hxp,nt,kt,d);
    $|  int r0=2*tig, r1=r0+1;
    $|  #pragma unroll
    $|  for(int ti=0;ti<2;ti++){
    $|    int c0=(warp*2+ti)*16+gid;
    $|    if(r0<cnt){out_s[r0][c0]=d[ti][0];out_s[r0][c0+8]=d[ti][2];}
    $|    if(r1<cnt){out_s[r1][c0]=d[ti][1];out_s[r1][c0+8]=d[ti][3];}
    $|  }
    $|  __syncthreads();
    $|  if constexpr(Partial){
    $|    int c=blockIdx.x*128+threadIdx.x;
    $|    for(int m=0;m<cnt;m++){
    $|      pbuf[(long long)((s_ri[m]*14+s_ds[m])*4+part)*1152+c]=out_s[m][threadIdx.x];
    $|    }
    $|  }else{
    $|    int base=blockIdx.x*128;
    $|    for(int m=warp;m<cnt;m+=4){
    $|      store_wht128(out_s[m],sv+shift+base,y+(long long)(s_ri[m]*os+s_ds[m])*full+shift+base);
    $|    }
    $|  }
    $|}
  code
}
