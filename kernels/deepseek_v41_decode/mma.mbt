///|
/// Pure MoonBit AOT CUDA codegen for Blackwell (`sm_121a`) Tensor Core
/// `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` EXL3 dequant-into-registers.
///
/// Each lane owns a circular EXL3 window. Decode directly into MMA operand
/// pairs and keep the accumulation and the final Hadamard order unchanged.
fn mma() -> String {
  let code =
    $|// Eight consecutive EXL3 values overlap by 16 minus the code width.
    $|// Even at the last lane, the final state ends at the tile boundary.
    $|template<int HB>
    $|struct Packet {
    $|  static_assert(HB==5 || HB==6 || HB==8 || HB==10 || HB==12);
    $|  unsigned first,second,third;
    $|  int skip;
    $|  __device__ __forceinline__ Packet(const unsigned* t,int lane){
    $|    int bit=lane*(4*HB)+(HB/2)-16;
    $|    skip=bit&31;
    $|    int word=bit>>5;
    $|    first=t[word<0?4*HB-1:word];
    $|    second=t[word+1];
    $|    if constexpr(HB>8)third=t[min(word+2,4*HB-1)];
    $|    else third=0;
    $|  }
    $|  __device__ __forceinline__ void fragments(unsigned (&f)[4]) const {
    $|    unsigned a=__funnelshift_l(second,first,skip);
    $|    unsigned b=__funnelshift_l(third,second,skip);
    $|    unsigned code[8];
    $|    #pragma unroll
    $|    for(int j=0;j<8;j++){
    $|      int shift=((j+1)*HB)/2-HB/2;
    $|      unsigned word=shift<32?__funnelshift_l(b,a,shift):(b<<(shift-32));
    $|      // The byte sum is in [0,1020], exactly representable in the
    $|      // mantissa of half(1024). Construct both operands without int->float.
    $|      code[j]=__dp4a((word>>16)*0x83DCD12Du,0x01010101u,0x6400u);
    $|    }
    $|    unsigned scale=__half_as_ushort(__float2half_rn(0.00676727294921875f))*0x10001u;
    $|    unsigned bias=__half_as_ushort(__float2half_rn(-10.3828125f))*0x10001u;
    $|    #pragma unroll
    $|    for(int j=0;j<4;j++){
    $|      unsigned pair=__byte_perm(code[2*j],code[2*j+1],0x5410);
    $|      asm("fma.rn.f16x2 %0,%1,%2,%3;":"=r"(f[j]):"r"(pair),"r"(scale),"r"(bias));
    $|    }
    $|  }
    $|};
    $|__device__ __forceinline__ void store_wht128(const float* row,const __half* sv,B* y);
    $|// Both expert and attention projections use adjacent full N16 tiles.
    $|// Each warp consumes two. Keep the original MMA order within each K slice.
    $|template<int HB,int pd,bool Tail>
    $|__device__ __forceinline__ void prefetch_dot(
    $|    const unsigned* ptr,const __half* hxp,int nt,int kt,float (&d)[2][4]){
    $|  // The shortest split is the 1280-wide index query (5 K16 tiles).
    $|  // This initial fill is always full. Only the final group can be short.
    $|  static_assert(pd==2 || pd==4);
    $|  constexpr int words=HB*4;
    $|  const int warp=threadIdx.x>>5, wtid=threadIdx.x&31, tig=wtid&3;
    $|  // Retain the exact per-column FP32 fold. Prefetch independent weights
    $|  // and activations into registers. Only one staging row per warp.
    $|  __shared__ __align__(16) unsigned tile[4][2*words];
    $|  uint4 vec[pd]; unsigned in0[pd],in1[pd];
    $|  unsigned long long cold,hot;
    $|  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;":"=l"(cold));
    $|  asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;":"=l"(hot));
    $|  auto ahead=[&](int slot,int t){
    $|    if(wtid<words/2){
    $|      auto &v=vec[slot];
    $|      asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3},[%4],%5;"
    $|        :"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"l"(ptr+(long long)t*nt*words+4*wtid),"l"(cold));
    $|    }
    $|    in0[slot]=in1[slot]=0;
    $|    if(hxp){
    $|      auto p=hxp+16*t+2*tig;
    $|      asm volatile("ld.global.L2::cache_hint.u32 %0,[%1],%2;":"=r"(in0[slot]):"l"(p),"l"(hot));
    $|      asm volatile("ld.global.L2::cache_hint.u32 %0,[%1],%2;":"=r"(in1[slot]):"l"(p+8),"l"(hot));
    $|    }
    $|  };
    $|  #pragma unroll
    $|  for(int z=0;z<pd;z++)ahead(z,z);
    $|  for(int t=0;t<kt;t+=pd){
    $|    #pragma unroll
    $|    for(int z=0;z<pd;z++){
    $|      if constexpr(Tail){if(t+z>=kt)break;}
    $|      __syncwarp();
    $|      if(wtid<words/2)reinterpret_cast<uint4*>(tile[warp])[wtid]=vec[z];
    $|      unsigned b0=in0[z],b1=in1[z];
    $|      if(t+z+pd<kt)ahead(z,t+z+pd);
    $|      __syncwarp();
    $|      Packet<HB> left(tile[warp],wtid),right(tile[warp]+words,wtid);
    $|      #pragma unroll
    $|      for(int ti=0;ti<2;ti++){
    $|        unsigned frag[4];
    $|        (ti?right:left).fragments(frag);
    $|        asm volatile(
    $|          "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
    $|          "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
    $|          : "+f"(d[ti][0]), "+f"(d[ti][1]), "+f"(d[ti][2]), "+f"(d[ti][3])
    $|          : "r"(frag[0]), "r"(frag[2]), "r"(frag[1]), "r"(frag[3]), "r"(b0), "r"(b1));
    $|      }
    $|    }
    $|  }
    $|}
    $|template<int HB,int R,bool Partial=false,int Depth=2,bool Stream=false>
    $|__device__ __forceinline__ void dot_mma(
    $|    const unsigned* __restrict__ tr,const __half* __restrict__ hx,
    $|    const __half* sv,B* y,int k,int n,int stride,int offset=0,int full=0,int width=H){
    $|  constexpr int words=HB*4;
    $|  const int warp=threadIdx.x>>5, wtid=threadIdx.x&31;
    $|  const int gid=wtid>>2, tig=wtid&3;
    $|  __shared__ float out_s[R][128];
    $|  float d[2][4]={};
    $|  const int base_tile=blockIdx.x*8+offset/16+warp*2;
    $|  const int nt=n/16, kt=k>>4;
    $|  const __half* hxr=(gid<R)?(hx+(long long)gid*stride*k):nullptr;
    $|  const unsigned* first=tr+base_tile*words;
    $|  if constexpr(Stream){
    $|    prefetch_dot<HB,Depth,true>(first,hxr,nt,kt,d);
    $|  }else{
    $|    __shared__ __align__(16) unsigned stage[4][3][2*words];
    $|    const long long k_stride=(long long)nt*words;
    $|    auto load=[&](int slot,int t){
    $|      if(wtid<words/2 && base_tile<nt && t<kt){
    $|        unsigned sm=__cvta_generic_to_shared(stage[warp][slot]+4*wtid);
    $|        const unsigned* gm=first+k_stride*t+4*wtid;
    $|        asm volatile("cp.async.cg.shared.global [%0],[%1],16;"::"r"(sm),"l"(gm):"memory");
    $|      }
    $|      asm volatile("cp.async.commit_group;":::"memory");
    $|    };
    $|    load(0,0);
    $|    load(1,1);
    $|    #pragma unroll 1
    $|    for(int t=0;t<kt;t++){
    $|      int slot=t%3;
    $|      load((t+2)%3,t+2);
    $|      asm volatile("cp.async.wait_group 2;":::"memory");
    $|      __syncwarp();
    $|      const unsigned* st=stage[warp][slot];
    $|      Packet<HB> left(st,wtid),right(st+words,wtid);
    $|      __syncwarp();
    $|      int i=t<<4;
    $|      unsigned b0=0u, b1=0u;
    $|      if(hxr){
    $|        b0=__ldg(reinterpret_cast<const unsigned*>(hxr+i+2*tig));
    $|        b1=__ldg(reinterpret_cast<const unsigned*>(hxr+i+2*tig+8));
    $|      }
    $|      #pragma unroll
    $|      for(int ti=0;ti<2;ti++){
    $|        if(base_tile+ti>=nt)continue;
    $|        unsigned frag[4];
    $|        (ti?right:left).fragments(frag);
    $|        asm volatile(
    $|          "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
    $|          "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
    $|          : "+f"(d[ti][0]), "+f"(d[ti][1]), "+f"(d[ti][2]), "+f"(d[ti][3])
    $|          : "r"(frag[0]), "r"(frag[2]), "r"(frag[1]), "r"(frag[3]), "r"(b0), "r"(b1));
    $|      }
    $|    }
    $|    asm volatile("cp.async.wait_group 0;":::"memory");
    $|  }
    $|  int r0=2*tig, r1=r0+1;
    $|  #pragma unroll
    $|  for(int ti=0;ti<2;ti++){
    $|    int c0=(warp*2+ti)*16+gid;
    $|    if(r0<R){out_s[r0][c0]=d[ti][0];out_s[r0][c0+8]=d[ti][2];}
    $|    if(r1<R){out_s[r1][c0]=d[ti][1];out_s[r1][c0+8]=d[ti][3];}
    $|  }
    $|  __syncthreads();
    $|  if constexpr(Partial){
    $|    int c=blockIdx.x*128+threadIdx.x;
    $|    #pragma unroll
    $|    for(int r=0;r<R;r++){
    $|      if(c<width)reinterpret_cast<float*>(y)[(long long)r*(full?full:width)+c]=out_s[r][threadIdx.x];
    $|    }
    $|  }else{
    $|    int base=blockIdx.x*128;
    $|    if(base+offset<n){
    $|      for(int r=warp;r<R;r+=4){
    $|        store_wht128(out_s[r],sv+base,y+(long long)r*stride*(full?full:n)+base);
    $|      }
    $|    }
    $|  }
    $|}
    $|// A warp handles all 128 channels of one row. The original five XOR
    $|// stages stay within each 32-column quarter. Finish the two cross-quarter
    $|// butterflies in registers instead of five CTA barriers per output row.
    $|__device__ __forceinline__ void store_wht128(const float* row,const __half* sv,B* y){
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
    $|  float v[4]={a+c,b+d,a-c,b-d};
    $|  #pragma unroll
    $|  for(int q=0;q<4;q++){
    $|    int i=q*32+lane;
    $|    y[i]=B((v[q]*(1.f/128.f))*float(__ldg(sv+i)));
    $|  }
    $|}
    $|__device__ __forceinline__ void store_wht128_f32(const float* row,const __half* sv,float* y){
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
    $|  float v[4]={a+c,b+d,a-c,b-d};
    $|  #pragma unroll
    $|  for(int q=0;q<4;q++){
    $|    int i=q*32+lane;
    $|    y[i]=(v[q]*(1.f/128.f))*float(__ldg(sv+i));
    $|  }
    $|}
    $|__device__ __forceinline__ void add_wht128_f32(const float* row,const __half* sv,float* y,float w){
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
    $|  float v[4]={a+c,b+d,a-c,b-d};
    $|  #pragma unroll
    $|  for(int q=0;q<4;q++){
    $|    int i=q*32+lane;
    $|    atomicAdd(y+i,((v[q]*(1.f/128.f))*float(__ldg(sv+i)))*w);
    $|  }
    $|}
    $|// Wide 32-row prefill Tensor Core MMA: decodes each EXL3 packet once and runs 4x m16n8k16 passes.
    $|// Repack two K8 fragments per lane into the four adjacent values
    $|// expected by native m16n8k32. Two K16 iterations form one MMA.
    $|#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    $|__device__ __forceinline__ unsigned e4_fragment(unsigned a,unsigned b) {
    $|  unsigned short lo,hi;
    $|  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(lo) : "r"(a));
    $|  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(hi) : "r"(b));
    $|  unsigned ab=unsigned(lo)|(unsigned(hi)<<16);
    $|  int lane=threadIdx.x%4, src=2*(lane&1);
    $|  unsigned x=__shfl_sync(0xffffffff,ab,src,4);
    $|  unsigned y=__shfl_sync(0xffffffff,ab,src+1,4);
    $|  return __byte_perm(x,y,lane<2?0x5410:0x7632);
    $|}
    $|#endif
    $|template<int HB,int G,bool Partial=false,bool FP8=false>
    $|__device__ __forceinline__ void dot_mma_wide(
    $|    const unsigned* __restrict__ tr,const __half* __restrict__ hx,
    $|    const __half* sv,B* y,int k,int n,int stride,int offset=0,int full=0,int width=H){
    $|  constexpr int words=HB*4;
    $|  constexpr int depth=2;
    $|  const int warp=threadIdx.x>>5, wtid=threadIdx.x&31;
    $|  const int gid=wtid>>2, tig=wtid&3;
    $|  __shared__ float out_s[8][128];
    $|  __shared__ __align__(16) unsigned stage[4][2*words];
    $|  float d[G][2][4]={};
    $|  const int base_tile=blockIdx.x*8+offset/16+warp*2;
    $|  const int nt=n/16;
    $|  const unsigned* first=tr+base_tile*words;
    $|  const long long row_hx_stride=(long long)stride*k;
    $|  const __half* hxr[G];
    $|  #pragma unroll
    $|  for(int g=0;g<G;g++)hxr[g]=hx+(long long)(g*8+gid)*row_hx_stride;
    $|  uint4 ring[depth];
    $|  #pragma unroll
    $|  for(int z=0;z<depth;z++){
    $|    if(wtid<words/2 && base_tile<nt)ring[z]=__ldg((const uint4*)(first+(long long)nt*words*z)+wtid);
    $|  }
    $|  unsigned prevA[2][2]={},prevB[G]={};
    $|  for(int q=0;q<k;q+=16*depth){
    $|    #pragma unroll
    $|    for(int z=0;z<depth;z++){
    $|      int i=q+16*z;
    $|      __syncwarp();
    $|      if(wtid<words/2 && base_tile<nt){
    $|        ((uint4*)stage[warp])[wtid]=ring[z];
    $|        if(i+16*depth<k)ring[z]=__ldg((const uint4*)(first+(long long)nt*words*(i/16+depth))+wtid);
    $|      }
    $|      __syncwarp();
    $|      Packet<HB> left(stage[warp],wtid),right(stage[warp]+words,wtid);
    $|      unsigned b0[G], b1[G];
    $|      #pragma unroll
    $|      for(int g=0;g<G;g++){
    $|        b0[g]=__ldg(reinterpret_cast<const unsigned*>(hxr[g]+i+2*tig));
    $|        b1[g]=__ldg(reinterpret_cast<const unsigned*>(hxr[g]+i+2*tig+8));
    $|      }
    $|#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    $|      unsigned qb[G];
    $|      if constexpr(FP8){
    $|        #pragma unroll
    $|        for(int g=0;g<G;g++){
    $|          qb[g]=e4_fragment(b0[g],b1[g]);
    $|          if(!z)prevB[g]=qb[g];
    $|        }
    $|      }
    $|#endif
    $|      #pragma unroll
    $|      for(int ti=0;ti<2;ti++){
    $|        if(base_tile+ti>=nt)continue;
    $|        unsigned frag[4];
    $|        (ti?right:left).fragments(frag);
    $|#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    $|        if constexpr(FP8){
    $|          unsigned lo=e4_fragment(frag[0],frag[1]),hi=e4_fragment(frag[2],frag[3]);
    $|          if(!z){prevA[ti][0]=lo;prevA[ti][1]=hi;continue;}
    $|          #pragma unroll
    $|          for(int g=0;g<G;g++){
    $|            asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
    $|              "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
    $|              :"+f"(d[g][ti][0]),"+f"(d[g][ti][1]),"+f"(d[g][ti][2]),"+f"(d[g][ti][3])
    $|              :"r"(prevA[ti][0]),"r"(prevA[ti][1]),"r"(lo),"r"(hi),"r"(prevB[g]),"r"(qb[g]));
    $|          }
    $|        } else
    $|#endif
    $|        #pragma unroll
    $|        for(int g=0;g<G;g++){
    $|          asm volatile(
    $|            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
    $|            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
    $|            : "+f"(d[g][ti][0]), "+f"(d[g][ti][1]), "+f"(d[g][ti][2]), "+f"(d[g][ti][3])
    $|            : "r"(frag[0]), "r"(frag[2]), "r"(frag[1]), "r"(frag[3]), "r"(b0[g]), "r"(b1[g]));
    $|        }
    $|      }
    $|    }
    $|  }
    $|  int r0=2*tig, r1=r0+1;
    $|  int c=blockIdx.x*128+threadIdx.x;
    $|  #pragma unroll
    $|  for(int g=0;g<G;g++){
    $|    __syncthreads();
    $|    #pragma unroll
    $|    for(int ti=0;ti<2;ti++){
    $|      int c0=(warp*2+ti)*16+gid;
    $|      out_s[r0][c0]=d[g][ti][0];out_s[r0][c0+8]=d[g][ti][2];
    $|      out_s[r1][c0]=d[g][ti][1];out_s[r1][c0+8]=d[g][ti][3];
    $|    }
    $|    __syncthreads();
    $|    if constexpr(Partial){
    $|      #pragma unroll
    $|      for(int r=0;r<8;r++){
    $|        if(c<width)reinterpret_cast<float*>(y)[(long long)(g*8+r)*(full?full:width)+c]=out_s[r][threadIdx.x];
    $|      }
    $|    }else{
    $|      int base=blockIdx.x*128;
    $|      if(base+offset<n){
    $|        for(int r=warp;r<8;r+=4)
    $|          store_wht128(out_s[r],sv+base,y+(long long)(g*8+r)*stride*(full?full:n)+base);
    $|      }
    $|    }
    $|  }
    $|}
  code + "\n" + mma_emit()
}
