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
    $|    #pragma unroll
    $|    for(int j=0;j<4;j++){
    $|      __half2 pair=__halves2half2(__ushort_as_half(code[2*j]),__ushort_as_half(code[2*j+1]));
    $|      __half2 w=__hfma2(pair,__float2half2_rn(0.00676727294921875f),__float2half2_rn(-10.3828125f));
    $|      f[j]=__half_as_ushort(w.x)|(unsigned(__half_as_ushort(w.y))<<16);
    $|    }
    $|  }
    $|};
    $|template<int HB,int R,bool Partial=false,int Depth=2>
    $|__device__ __forceinline__ void dot_mma(
    $|    const unsigned* __restrict__ tr,const __half* __restrict__ hx,
    $|    const __half* sv,B* y,int k,int n,int stride,int offset=0,int full=0,int width=H){
    $|  constexpr int words=HB*4;
    $|  constexpr int depth=Depth;
    $|  const int warp=threadIdx.x>>5, wtid=threadIdx.x&31;
    $|  const int gid=wtid>>2, tig=wtid&3;
    $|  __shared__ float out_s[R][128];
    $|  __shared__ float tmp[128];
    $|  __shared__ __align__(16) unsigned stage[4][2][2*words];
    $|  float d[2][4]={};
    $|  const int base_tile=blockIdx.x*8+offset/16+warp*2;
    $|  const int nt=n/16;
    $|  const __half* hxr=(gid<R)?(hx+(long long)gid*stride*k):nullptr;
    $|  const unsigned* first=tr+base_tile*words;
    $|  uint4 ring[depth];
    $|  #pragma unroll
    $|  for(int z=0;z<depth;z++){
    $|    if(wtid<words/2 && base_tile<nt)ring[z]=__ldg((const uint4*)(first+(long long)nt*words*z)+wtid);
    $|  }
    $|  for(int q=0;q<k;q+=16*depth){
    $|    #pragma unroll
    $|    for(int z=0;z<depth;z++){
    $|      int i=q+16*z;
    $|      unsigned* st=stage[warp][z&1];
    $|      if(wtid<words/2 && base_tile<nt){
    $|        ((uint4*)st)[wtid]=ring[z];
    $|        if(i+16*depth<k)ring[z]=__ldg((const uint4*)(first+(long long)nt*words*(i/16+depth))+wtid);
    $|      }
    $|      __syncwarp();
    $|      Packet<HB> left(st,wtid),right(st+words,wtid);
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
    $|// Wide 32-row prefill Tensor Core MMA: decodes each EXL3 packet once and runs 4x m16n8k16 passes.
    $|template<int HB,int G,bool Partial=false>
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
    $|      #pragma unroll
    $|      for(int ti=0;ti<2;ti++){
    $|        if(base_tile+ti>=nt)continue;
    $|        unsigned frag[4];
    $|        (ti?right:left).fragments(frag);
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
    $|// Tensor Core grouped MoE dot product for 1..8 active rows using the same packet layout as dense projections.
    $|template<int HB,bool Partial=false>
    $|__device__ __forceinline__ void dot_mma_grouped(
    $|    const unsigned* __restrict__ tr,const __half* __restrict__ hx,
    $|    const __half* sv,B* y,float* pbuf,int k_full,int ks,int k,int n,int full,int shift,int os,int part,
    $|    int cnt,const int* s_ri,const int* s_ds,const int* s_hs){
    $|  constexpr int words=HB*4;
    $|  const int warp=threadIdx.x>>5, wtid=threadIdx.x&31;
    $|  const int gid=wtid>>2, tig=wtid&3;
    $|  __shared__ float out_s[8][128];
    $|  __shared__ float tmp[128];
    $|  float d[2][4]={};
    $|  const int base_tile=blockIdx.x*8+warp*2;
    $|  const int nt=n/16;
    $|  const __half* hxp=(gid<cnt)?(hx+(long long)s_hs[gid]*k_full+ks):nullptr;
    $|  // Neighbouring lanes share EXL3 words. Fetch each aligned uint4 once
    $|  // per warp, then let lanes read their overlapping windows locally.
    $|  // Target HB<=6 routed Gate/Up and all Down/prefill use 4-stage prefetching (k % 64 == 0).
    $|  constexpr int depth=(Partial && HB>6)?2:4;
    $|  static_assert(words/2<=32 && H%(16*depth)==0 && 1152%(16*depth)==0);
    $|  __shared__ __align__(16) unsigned stage[4][2][2*words];
    $|  const unsigned* first=tr+base_tile*words;
    $|  uint4 ring[depth];
    $|  #pragma unroll
    $|  for(int z=0;z<depth;z++){
    $|    if(wtid<words/2)ring[z]=__ldg((const uint4*)(first+nt*words*z)+wtid);
    $|  }
    $|  for(int q=0;q<k;q+=16*depth){
    $|    #pragma unroll
    $|    for(int z=0;z<depth;z++){
    $|      int i=q+16*z;
    $|      unsigned* st=stage[warp][z&1];
    $|      if(wtid<words/2){
    $|        ((uint4*)st)[wtid]=ring[z];
    $|        if(i+16*depth<k)ring[z]=__ldg((const uint4*)(first+nt*words*(i/16+depth))+wtid);
    $|      }
    $|      __syncwarp();
    $|      Packet<HB> left(st,wtid),right(st+words,wtid);
    $|      unsigned b0=0u, b1=0u;
    $|      if(hxp){
    $|        b0=__ldg(reinterpret_cast<const unsigned*>(hxp+i+2*tig));
    $|        b1=__ldg(reinterpret_cast<const unsigned*>(hxp+i+2*tig+8));
    $|      }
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
    $|// Wide 16-row grouped MoE prefill (G=2, depth=2, 0 bytes stack, 0 spills): reads each expert's weights ONCE per 16 active rows.
    $|template<int HB>
    $|__device__ __forceinline__ void dot_mma_grouped_16(
    $|    const unsigned* __restrict__ tr,const __half* __restrict__ hx,
    $|    const __half* sv,B* y,int k,int n,int full,int shift,int os,
    $|    int cnt,const int* s_ri,const int* s_ds,const int* s_hs){
    $|  constexpr int words=HB*4;
    $|  constexpr int depth=2;
    $|  const int warp=threadIdx.x>>5, wtid=threadIdx.x&31;
    $|  const int gid=wtid>>2, tig=wtid&3;
    $|  __shared__ float out_s[8][128];
    $|  __shared__ float tmp[128];
    $|  __shared__ __align__(16) unsigned stage[4][2*words];
    $|  const int base_tile=blockIdx.x*8+warp*2;
    $|  const int nt=n/16;
    $|  const unsigned* first=tr+base_tile*words;
    $|  float d00=0.f,d01=0.f,d02=0.f,d03=0.f,d10=0.f,d11=0.f,d12=0.f,d13=0.f;
    $|  float e00=0.f,e01=0.f,e02=0.f,e03=0.f,e10=0.f,e11=0.f,e12=0.f,e13=0.f;
    $|  const __half* hxp0=(gid<cnt)?(hx+(long long)s_hs[gid]*k):nullptr;
    $|  const __half* hxp1=(gid+8<cnt)?(hx+(long long)s_hs[gid+8]*k):nullptr;
    $|  uint4 ring[depth];
    $|  #pragma unroll
    $|  for(int z=0;z<depth;z++){
    $|    if(wtid<words/2)ring[z]=__ldg((const uint4*)(first+(long long)nt*words*z)+wtid);
    $|  }
    $|  for(int q=0;q<k;q+=16*depth){
    $|    #pragma unroll
    $|    for(int z=0;z<depth;z++){
    $|      int i=q+16*z;
    $|      __syncwarp();
    $|      if(wtid<words/2){
    $|        ((uint4*)stage[warp])[wtid]=ring[z];
    $|        if(i+16*depth<k)ring[z]=__ldg((const uint4*)(first+(long long)nt*words*(i/16+depth))+wtid);
    $|      }
    $|      __syncwarp();
    $|      Packet<HB> left(stage[warp],wtid),right(stage[warp]+words,wtid);
    $|      unsigned b00=0u,b01=0u,b10=0u,b11=0u;
    $|      if(hxp0){
    $|        b00=__ldg(reinterpret_cast<const unsigned*>(hxp0+i+2*tig));
    $|        b01=__ldg(reinterpret_cast<const unsigned*>(hxp0+i+2*tig+8));
    $|      }
    $|      if(hxp1){
    $|        b10=__ldg(reinterpret_cast<const unsigned*>(hxp1+i+2*tig));
    $|        b11=__ldg(reinterpret_cast<const unsigned*>(hxp1+i+2*tig+8));
    $|      }
    $|      unsigned fl[4], fr[4];
    $|      left.fragments(fl);
    $|      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};":"+f"(d00),"+f"(d01),"+f"(d02),"+f"(d03):"r"(fl[0]),"r"(fl[2]),"r"(fl[1]),"r"(fl[3]),"r"(b00),"r"(b01));
    $|      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};":"+f"(e00),"+f"(e01),"+f"(e02),"+f"(e03):"r"(fl[0]),"r"(fl[2]),"r"(fl[1]),"r"(fl[3]),"r"(b10),"r"(b11));
    $|      right.fragments(fr);
    $|      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};":"+f"(d10),"+f"(d11),"+f"(d12),"+f"(d13):"r"(fr[0]),"r"(fr[2]),"r"(fr[1]),"r"(fr[3]),"r"(b00),"r"(b01));
    $|      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};":"+f"(e10),"+f"(e11),"+f"(e12),"+f"(e13):"r"(fr[0]),"r"(fr[2]),"r"(fr[1]),"r"(fr[3]),"r"(b10),"r"(b11));
    $|    }
    $|  }
    $|  int r0=2*tig, r1=r0+1, c=blockIdx.x*128+threadIdx.x;
    $|  int c0=(warp*2)*16+gid, c1=(warp*2+1)*16+gid;
    $|  int cnt0=min(8,cnt);
    $|  if(r0<cnt0){out_s[r0][c0]=d00;out_s[r0][c0+8]=d02;out_s[r0][c1]=d10;out_s[r0][c1+8]=d12;}
    $|  if(r1<cnt0){out_s[r1][c0]=d01;out_s[r1][c0+8]=d03;out_s[r1][c1]=d11;out_s[r1][c1+8]=d13;}
    $|  __syncthreads();
    $|  for(int m=0;m<cnt0;m++){
    $|    float v=wht(out_s[m][threadIdx.x],tmp);
    $|    y[(long long)(s_ri[m]*os+s_ds[m])*full+shift+c]=B((v*(1.f/128.f))*float(__ldg(sv+shift+c)));
    $|  }
    $|  int cnt1=cnt-8;
    $|  if(cnt1>0){
    $|    __syncthreads();
    $|    if(r0<cnt1){out_s[r0][c0]=e00;out_s[r0][c0+8]=e02;out_s[r0][c1]=e10;out_s[r0][c1+8]=e12;}
    $|    if(r1<cnt1){out_s[r1][c0]=e01;out_s[r1][c0+8]=e03;out_s[r1][c1]=e11;out_s[r1][c1+8]=e13;}
    $|    __syncthreads();
    $|    for(int m=0;m<cnt1;m++){
    $|      float v=wht(out_s[m][threadIdx.x],tmp);
    $|      y[(long long)(s_ri[8+m]*os+s_ds[8+m])*full+shift+c]=B((v*(1.f/128.f))*float(__ldg(sv+shift+c)));
    $|    }
    $|  }
    $|}
    $|// Wide 32-row grouped MoE prefill (G=4, depth=2, 0 bytes stack, 0 spills): reads each expert's weights ONCE per 32 active rows.
    $|template<int HB>
    $|__device__ __forceinline__ void dot_mma_grouped_32(
    $|    const unsigned* __restrict__ tr,const __half* __restrict__ hx,
    $|    const __half* sv,B* y,int k,int n,int full,int shift,int os,
    $|    int cnt,const int* s_ri,const int* s_ds,const int* s_hs){
    $|  constexpr int words=HB*4;
    $|  constexpr int depth=2;
    $|  const int warp=threadIdx.x>>5, wtid=threadIdx.x&31;
    $|  const int gid=wtid>>2, tig=wtid&3;
    $|  __shared__ float out_s[8][128];
    $|  __shared__ __align__(16) unsigned stage[4][2*words];
    $|  const int base_tile=blockIdx.x*8+warp*2;
    $|  const int nt=n/16;
    $|  const unsigned* first=tr+base_tile*words;
    $|  float d00=0.f,d01=0.f,d02=0.f,d03=0.f,d10=0.f,d11=0.f,d12=0.f,d13=0.f;
    $|  float e00=0.f,e01=0.f,e02=0.f,e03=0.f,e10=0.f,e11=0.f,e12=0.f,e13=0.f;
    $|  float f00=0.f,f01=0.f,f02=0.f,f03=0.f,f10=0.f,f11=0.f,f12=0.f,f13=0.f;
    $|  float g00=0.f,g01=0.f,g02=0.f,g03=0.f,g10=0.f,g11=0.f,g12=0.f,g13=0.f;
    $|  const __half* hxp0=(gid<cnt)?(hx+(long long)s_hs[gid]*k):nullptr;
    $|  const __half* hxp1=(gid+8<cnt)?(hx+(long long)s_hs[gid+8]*k):nullptr;
    $|  const __half* hxp2=(gid+16<cnt)?(hx+(long long)s_hs[gid+16]*k):nullptr;
    $|  const __half* hxp3=(gid+24<cnt)?(hx+(long long)s_hs[gid+24]*k):nullptr;
    $|  uint4 ring[depth];
    $|  #pragma unroll
    $|  for(int z=0;z<depth;z++){
    $|    if(wtid<words/2)ring[z]=__ldg((const uint4*)(first+(long long)nt*words*z)+wtid);
    $|  }
    $|  for(int q=0;q<k;q+=16*depth){
    $|    #pragma unroll
    $|    for(int z=0;z<depth;z++){
    $|      int i=q+16*z;
    $|      __syncwarp();
    $|      if(wtid<words/2){
    $|        ((uint4*)stage[warp])[wtid]=ring[z];
    $|        if(i+16*depth<k)ring[z]=__ldg((const uint4*)(first+(long long)nt*words*(i/16+depth))+wtid);
    $|      }
    $|      __syncwarp();
    $|      Packet<HB> left(stage[warp],wtid),right(stage[warp]+words,wtid);
    $|      unsigned b00=0u,b01=0u,b10=0u,b11=0u,b20=0u,b21=0u,b30=0u,b31=0u;
    $|      if(hxp0){b00=__ldg(reinterpret_cast<const unsigned*>(hxp0+i+2*tig));b01=__ldg(reinterpret_cast<const unsigned*>(hxp0+i+2*tig+8));}
    $|      if(hxp1){b10=__ldg(reinterpret_cast<const unsigned*>(hxp1+i+2*tig));b11=__ldg(reinterpret_cast<const unsigned*>(hxp1+i+2*tig+8));}
    $|      if(hxp2){b20=__ldg(reinterpret_cast<const unsigned*>(hxp2+i+2*tig));b21=__ldg(reinterpret_cast<const unsigned*>(hxp2+i+2*tig+8));}
    $|      if(hxp3){b30=__ldg(reinterpret_cast<const unsigned*>(hxp3+i+2*tig));b31=__ldg(reinterpret_cast<const unsigned*>(hxp3+i+2*tig+8));}
    $|      unsigned fl[4], fr[4];
    $|      left.fragments(fl);
    $|      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};":"+f"(d00),"+f"(d01),"+f"(d02),"+f"(d03):"r"(fl[0]),"r"(fl[2]),"r"(fl[1]),"r"(fl[3]),"r"(b00),"r"(b01));
    $|      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};":"+f"(e00),"+f"(e01),"+f"(e02),"+f"(e03):"r"(fl[0]),"r"(fl[2]),"r"(fl[1]),"r"(fl[3]),"r"(b10),"r"(b11));
    $|      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};":"+f"(f00),"+f"(f01),"+f"(f02),"+f"(f03):"r"(fl[0]),"r"(fl[2]),"r"(fl[1]),"r"(fl[3]),"r"(b20),"r"(b21));
    $|      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};":"+f"(g00),"+f"(g01),"+f"(g02),"+f"(g03):"r"(fl[0]),"r"(fl[2]),"r"(fl[1]),"r"(fl[3]),"r"(b30),"r"(b31));
    $|      right.fragments(fr);
    $|      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};":"+f"(d10),"+f"(d11),"+f"(d12),"+f"(d13):"r"(fr[0]),"r"(fr[2]),"r"(fr[1]),"r"(fr[3]),"r"(b00),"r"(b01));
    $|      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};":"+f"(e10),"+f"(e11),"+f"(e12),"+f"(e13):"r"(fr[0]),"r"(fr[2]),"r"(fr[1]),"r"(fr[3]),"r"(b10),"r"(b11));
    $|      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};":"+f"(f10),"+f"(f11),"+f"(f12),"+f"(f13):"r"(fr[0]),"r"(fr[2]),"r"(fr[1]),"r"(fr[3]),"r"(b20),"r"(b21));
    $|      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};":"+f"(g10),"+f"(g11),"+f"(g12),"+f"(g13):"r"(fr[0]),"r"(fr[2]),"r"(fr[1]),"r"(fr[3]),"r"(b30),"r"(b31));
    $|    }
    $|  }
    $|  int r0=2*tig, r1=r0+1, c=blockIdx.x*128;
    $|  int c0=(warp*2)*16+gid, c1=(warp*2+1)*16+gid;
    $|  auto flush=[&](int off,int n_g,float a00,float a01,float a02,float a03,float a10,float a11,float a12,float a13){
    $|    if(n_g<=0)return;
    $|    int m_cnt=min(8,n_g);
    $|    __syncthreads();
    $|    if(r0<m_cnt){out_s[r0][c0]=a00;out_s[r0][c0+8]=a02;out_s[r0][c1]=a10;out_s[r0][c1+8]=a12;}
    $|    if(r1<m_cnt){out_s[r1][c0]=a01;out_s[r1][c0+8]=a03;out_s[r1][c1]=a11;out_s[r1][c1+8]=a13;}
    $|    __syncthreads();
    $|    for(int m=warp;m<m_cnt;m+=4){
    $|      B* dst=y+(long long)(s_ri[off+m]*os+s_ds[off+m])*full+shift+c;
    $|      store_wht128(out_s[m],sv+shift+c,dst);
    $|    }
    $|  };
    $|  flush(0,cnt,d00,d01,d02,d03,d10,d11,d12,d13);
    $|  flush(8,cnt-8,e00,e01,e02,e03,e10,e11,e12,e13);
    $|  flush(16,cnt-16,f00,f01,f02,f03,f10,f11,f12,f13);
    $|  flush(24,cnt-24,g00,g01,g02,g03,g10,g11,g12,g13);
    $|}
    $|// In prefill consecutive rows are 8192 apart, each rank consumes 4096.
    $|template<int HB>
    $|__device__ __forceinline__ void wo8(const char* b,const Matrix* m,const __half* hx,B* out,int shift){
    $|  const unsigned* w=(const unsigned*)(b+m->tr)+(long long)shift*H*HB/64;
    $|  dot_mma<HB,8,true>(w,hx+(long long)blockIdx.y*8*8192+shift,nullptr,out+(long long)blockIdx.y*8*H*2,4096,H,2,0,H,H);
    $|}
    $|OP mat_wo8_hb5(const char* b,const Matrix* m,const __half* hx,B* out,const Pair* p){wo8<5>(b,m,hx,out,4096*p->rank);}
    $|OP mat_wo8_hb6(const char* b,const Matrix* m,const __half* hx,B* out,const Pair* p){wo8<6>(b,m,hx,out,4096*p->rank);}
    $|OP mat_wo8_hb8(const char* b,const Matrix* m,const __half* hx,B* out,const Pair* p){wo8<8>(b,m,hx,out,4096*p->rank);}
    $|OP mat_wo8_hb10(const char* b,const Matrix* m,const __half* hx,B* out,const Pair* p){wo8<10>(b,m,hx,out,4096*p->rank);}
    $|OP mat_wo8_hb12(const char* b,const Matrix* m,const __half* hx,B* out,const Pair* p){wo8<12>(b,m,hx,out,4096*p->rank);}
    $|template<int HB>
    $|__device__ __forceinline__ void wo32(const char* b,const Matrix* m,const __half* hx,B* out,int shift){
    $|  const unsigned* w=(const unsigned*)(b+m->tr)+(long long)shift*H*HB/64;
    $|  dot_mma_wide<HB,4,true>(w,hx+(long long)blockIdx.y*32*8192+shift,nullptr,out+(long long)blockIdx.y*32*H*2,4096,H,2,0,H,H);
    $|}
    $|OP mat_wo32_hb5(const char* b,const Matrix* m,const __half* hx,B* out,const Pair* p){wo32<5>(b,m,hx,out,4096*p->rank);}
    $|OP mat_wo32_hb6(const char* b,const Matrix* m,const __half* hx,B* out,const Pair* p){wo32<6>(b,m,hx,out,4096*p->rank);}
    $|OP mat_wo32_hb8(const char* b,const Matrix* m,const __half* hx,B* out,const Pair* p){wo32<8>(b,m,hx,out,4096*p->rank);}
    $|OP mat_wo32_hb10(const char* b,const Matrix* m,const __half* hx,B* out,const Pair* p){wo32<10>(b,m,hx,out,4096*p->rank);}
    $|OP mat_wo32_hb12(const char* b,const Matrix* m,const __half* hx,B* out,const Pair* p){wo32<12>(b,m,hx,out,4096*p->rank);}
    $|template<int R>
    $|__device__ __forceinline__ void head_tp_mma(const char* base,const Matrix* m,const __half* hx,B* y,const Pair* p){
    $|  int row=blockIdx.y*R;
    $|  Matrix d=m[0];
    $|  const auto tr=(const unsigned*)(base+d.tr);
    $|  const auto sv=(const __half*)(base+d.sv)+int(p->rank)*64640;
    $|  dot_mma<12,R,false,4>(tr,hx+(long long)row*H,sv,y+(long long)row*64640,H,64640,1,0,64640);
    $|}
    $|OP mat_head_tp_1(const char* b,const Matrix* m,const __half* x,B* y,const Pair* p){head_tp_mma<1>(b,m,x,y,p);}
    $|OP mat_head_tp_2(const char* b,const Matrix* m,const __half* x,B* y,const Pair* p){head_tp_mma<2>(b,m,x,y,p);}
    $|OP mat_head_tp_3(const char* b,const Matrix* m,const __half* x,B* y,const Pair* p){head_tp_mma<3>(b,m,x,y,p);}
    $|OP mat_head_tp_4(const char* b,const Matrix* m,const __half* x,B* y,const Pair* p){head_tp_mma<4>(b,m,x,y,p);}
    $|OP mat_head_tp_5(const char* b,const Matrix* m,const __half* x,B* y,const Pair* p){head_tp_mma<5>(b,m,x,y,p);}
    $|OP mat_head_tp_6(const char* b,const Matrix* m,const __half* x,B* y,const Pair* p){head_tp_mma<6>(b,m,x,y,p);}
    $|template<bool TP=false>
    $|__device__ __forceinline__ void project_mma8(const char* base,const Matrix* m,const int* ids,const __half* hx,B* y,int rank=0){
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
    $|OP mat_eight(const char* b,const Matrix* m,const int* ids,const __half* x,B* y){project_mma8<false>(b,m,ids,x,y);}
    $|OP mat_tp_eight(const char* b,const Matrix* m,const int* ids,const __half* x,B* y,const Pair* p){project_mma8<true>(b,m,ids,x,y,p->rank);}
    $|template<bool TP,int HB>
    $|__device__ __forceinline__ void project_mma32(const char* base,const Matrix* m,const int* ids,const __half* hx,B* y,int rank=0){
    $|  int row=blockIdx.y*32, slot=row*gridDim.z+blockIdx.z;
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
    $|  dot_mma_wide<HB,4,false>(tr,hx,sv,y,k,n,gridDim.z,packed?0:shift,full);
    $|}
    $|OP mat_32_hb5(const char* b,const Matrix* m,const int* ids,const __half* x,B* y){project_mma32<false,5>(b,m,ids,x,y);}
    $|OP mat_32_hb6(const char* b,const Matrix* m,const int* ids,const __half* x,B* y){project_mma32<false,6>(b,m,ids,x,y);}
    $|OP mat_32_hb8(const char* b,const Matrix* m,const int* ids,const __half* x,B* y){project_mma32<false,8>(b,m,ids,x,y);}
    $|OP mat_32_hb10(const char* b,const Matrix* m,const int* ids,const __half* x,B* y){project_mma32<false,10>(b,m,ids,x,y);}
    $|OP mat_32_hb12(const char* b,const Matrix* m,const int* ids,const __half* x,B* y){project_mma32<false,12>(b,m,ids,x,y);}
    $|OP mat_tp_32_hb5(const char* b,const Matrix* m,const int* ids,const __half* x,B* y,const Pair* p){project_mma32<true,5>(b,m,ids,x,y,p->rank);}
    $|OP mat_tp_32_hb6(const char* b,const Matrix* m,const int* ids,const __half* x,B* y,const Pair* p){project_mma32<true,6>(b,m,ids,x,y,p->rank);}
    $|OP mat_tp_32_hb8(const char* b,const Matrix* m,const int* ids,const __half* x,B* y,const Pair* p){project_mma32<true,8>(b,m,ids,x,y,p->rank);}
    $|OP mat_tp_32_hb10(const char* b,const Matrix* m,const int* ids,const __half* x,B* y,const Pair* p){project_mma32<true,10>(b,m,ids,x,y,p->rank);}
    $|OP mat_tp_32_hb12(const char* b,const Matrix* m,const int* ids,const __half* x,B* y,const Pair* p){project_mma32<true,12>(b,m,ids,x,y,p->rank);}
  code
}
