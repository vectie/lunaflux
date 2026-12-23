///|
fn mma_emit() -> String {
  let code =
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
    $|  float d[2][4]={};
    $|  const int base_tile=blockIdx.x*8+warp*2;
    $|  const int nt=n/16, kt=k>>4;
    $|  const __half* hxp=(gid<cnt)?(hx+(long long)s_hs[gid]*k_full+ks):nullptr;
    $|  // 3-stage cp.async.cg pipeline: frees 16 live ring registers/thread and overlaps
    $|  // global->shared EXL3 weight fetches with register dequant + m16n8k16 MMA.
    $|  static_assert(words/2<=32);
    $|  __shared__ __align__(16) unsigned stage[4][3][2*words];
    $|  const unsigned* first=tr+base_tile*words;
    $|  const long long k_stride=(long long)nt*words;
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
    $|// Supports optional sm_120+ native FP8 m16n8k32 and fused weighted atomicAdd into oa_sum (eliminates partial DRAM round-trip).
    $|template<int HB,bool FP8=false,bool Combine=false>
    $|__device__ __forceinline__ void dot_mma_grouped_32(
    $|    const unsigned* __restrict__ tr,const __half* __restrict__ hx,
    $|    const __half* sv,B* y,int k,int n,int full,int shift,int os,
    $|    int cnt,const int* s_ri,const int* s_ds,const int* s_hs,
    $|    const float* prob=nullptr,float* oa_sum=nullptr){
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
    $|#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    $|    unsigned paL0=0u,paL1=0u,paR0=0u,paR1=0u,pb0=0u,pb1=0u,pb2=0u,pb3=0u;
    $|#endif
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
    $|      right.fragments(fr);
    $|#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    $|      if constexpr(FP8){
    $|        unsigned qb0=e4_fragment(b00,b01),qb1=e4_fragment(b10,b11),qb2=e4_fragment(b20,b21),qb3=e4_fragment(b30,b31);
    $|        unsigned loL=e4_fragment(fl[0],fl[1]),hiL=e4_fragment(fl[2],fl[3]);
    $|        unsigned loR=e4_fragment(fr[0],fr[1]),hiR=e4_fragment(fr[2],fr[3]);
    $|        if(!z){paL0=loL;paL1=hiL;paR0=loR;paR1=hiR;pb0=qb0;pb1=qb1;pb2=qb2;pb3=qb3;continue;}
    $|        asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};":"+f"(d00),"+f"(d01),"+f"(d02),"+f"(d03):"r"(paL0),"r"(paL1),"r"(loL),"r"(hiL),"r"(pb0),"r"(qb0));
    $|        asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};":"+f"(e00),"+f"(e01),"+f"(e02),"+f"(e03):"r"(paL0),"r"(paL1),"r"(loL),"r"(hiL),"r"(pb1),"r"(qb1));
    $|        asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};":"+f"(f00),"+f"(f01),"+f"(f02),"+f"(f03):"r"(paL0),"r"(paL1),"r"(loL),"r"(hiL),"r"(pb2),"r"(qb2));
    $|        asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};":"+f"(g00),"+f"(g01),"+f"(g02),"+f"(g03):"r"(paL0),"r"(paL1),"r"(loL),"r"(hiL),"r"(pb3),"r"(qb3));
    $|        asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};":"+f"(d10),"+f"(d11),"+f"(d12),"+f"(d13):"r"(paR0),"r"(paR1),"r"(loR),"r"(hiR),"r"(pb0),"r"(qb0));
    $|        asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};":"+f"(e10),"+f"(e11),"+f"(e12),"+f"(e13):"r"(paR0),"r"(paR1),"r"(loR),"r"(hiR),"r"(pb1),"r"(qb1));
    $|        asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};":"+f"(f10),"+f"(f11),"+f"(f12),"+f"(f13):"r"(paR0),"r"(paR1),"r"(loR),"r"(hiR),"r"(pb2),"r"(qb2));
    $|        asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};":"+f"(g10),"+f"(g11),"+f"(g12),"+f"(g13):"r"(paR0),"r"(paR1),"r"(loR),"r"(hiR),"r"(pb3),"r"(qb3));
    $|      } else
    $|#endif
    $|      {
    $|        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};":"+f"(d00),"+f"(d01),"+f"(d02),"+f"(d03):"r"(fl[0]),"r"(fl[2]),"r"(fl[1]),"r"(fl[3]),"r"(b00),"r"(b01));
    $|        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};":"+f"(e00),"+f"(e01),"+f"(e02),"+f"(e03):"r"(fl[0]),"r"(fl[2]),"r"(fl[1]),"r"(fl[3]),"r"(b10),"r"(b11));
    $|        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};":"+f"(f00),"+f"(f01),"+f"(f02),"+f"(f03):"r"(fl[0]),"r"(fl[2]),"r"(fl[1]),"r"(fl[3]),"r"(b20),"r"(b21));
    $|        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};":"+f"(g00),"+f"(g01),"+f"(g02),"+f"(g03):"r"(fl[0]),"r"(fl[2]),"r"(fl[1]),"r"(fl[3]),"r"(b30),"r"(b31));
    $|        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};":"+f"(d10),"+f"(d11),"+f"(d12),"+f"(d13):"r"(fr[0]),"r"(fr[2]),"r"(fr[1]),"r"(fr[3]),"r"(b00),"r"(b01));
    $|        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};":"+f"(e10),"+f"(e11),"+f"(e12),"+f"(e13):"r"(fr[0]),"r"(fr[2]),"r"(fr[1]),"r"(fr[3]),"r"(b10),"r"(b11));
    $|        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};":"+f"(f10),"+f"(f11),"+f"(f12),"+f"(f13):"r"(fr[0]),"r"(fr[2]),"r"(fr[1]),"r"(fr[3]),"r"(b20),"r"(b21));
    $|        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};":"+f"(g10),"+f"(g11),"+f"(g12),"+f"(g13):"r"(fr[0]),"r"(fr[2]),"r"(fr[1]),"r"(fr[3]),"r"(b30),"r"(b31));
    $|      }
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
    $|      if constexpr(Combine){
    $|        int row=s_ri[off+m], slot=s_ds[off+m];
    $|        add_wht128_f32(out_s[m],sv+c,oa_sum+(long long)row*H+c,prob[row*6+slot]);
    $|      }else{
    $|        B* dst=y+(long long)(s_ri[off+m]*os+s_ds[off+m])*full+shift+c;
    $|        store_wht128(out_s[m],sv+shift+c,dst);
    $|      }
    $|    }
    $|  };
    $|  flush(0,cnt,d00,d01,d02,d03,d10,d11,d12,d13);
    $|  flush(8,cnt-8,e00,e01,e02,e03,e10,e11,e12,e13);
    $|  flush(16,cnt-16,f00,f01,f02,f03,f10,f11,f12,f13);
    $|  flush(24,cnt-24,g00,g01,g02,g03,g10,g11,g12,g13);
    $|}
    $|// K32 B fragments are already paired by the activation transform.
    $|#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    $|// The FP8 MMA consumes two values from each of two neighboring EXL3 lanes.
    $|// Read the producing pair directly. Within each group of four consumers,
    $|// lanes 0/2 read pair 0,1 and lanes 1/3 read pair 2,3. Lanes 2/3 select
    $|// values 2,3 and 6,7 instead of 0,1 and 4,5.
    $|template<int HB>
    $|struct RoutedPacket {
    $|  static_assert(HB==5 || HB==6);
    $|  int w0,w1,w2;
    $|  unsigned skip;
    $|
    $|  __device__ __forceinline__ RoutedPacket(int lane){
    $|    int src=(lane&~3)+2*(lane&1);
    $|    int bit=src*4*HB+HB/2-16+((lane&2)?HB:0);
    $|    int word=bit>>5;
    $|    w0=word<0?4*HB-1:word;
    $|    w1=word+1;
    $|    // A window ending on the last bit never consumes the next word.
    $|    w2=min(word+2,4*HB-1);
    $|    skip=bit&31;
    $|  }
    $|
    $|  template<int Shift>
    $|  __device__ __forceinline__ static unsigned code(unsigned a,unsigned b){
    $|    static_assert(Shift+16<=64);
    $|    unsigned state;
    $|    if constexpr(Shift<32)state=__funnelshift_l(b,a,Shift)>>16;
    $|    else state=(b<<(Shift-32))>>16;
    $|    return __dp4a(state*0x83DCD12Du,0x01010101u,0x6400u);
    $|  }
    $|
    $|  template<int Shift>
    $|  __device__ __forceinline__ static unsigned short pair(unsigned a,unsigned b){
    $|    constexpr int delta=(HB+1)/2;
    $|    unsigned codes=__byte_perm(code<Shift>(a,b),code<Shift+delta>(a,b),0x5410);
    $|    // Keep the packed register intact between FMA and FP8 conversion.
    $|    unsigned scale=__half_as_ushort(__float2half_rn(0.00676727294921875f))*0x10001u;
    $|    unsigned bias=__half_as_ushort(__float2half_rn(-10.3828125f))*0x10001u;
    $|    unsigned f;
    $|    unsigned short e4;
    $|    asm("fma.rn.f16x2 %0,%1,%2,%3;":"=r"(f):"r"(codes),"r"(scale),"r"(bias));
    $|    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0,%1;":"=h"(e4):"r"(f));
    $|    return e4;
    $|  }
    $|
    $|  __device__ __forceinline__ uint2 read(const unsigned* p) const {
    $|    unsigned a=__funnelshift_l(p[w1],p[w0],skip);
    $|    unsigned b=__funnelshift_l(p[w2],p[w1],skip);
    $|    // Four codes advance 2*HB bits. The next producer starts 4*HB
    $|    // bits later. The widest window is 39 + 16 bits for HB6.
    $|    return make_uint2(__byte_perm(pair<0>(a,b),pair<4*HB>(a,b),0x5410),
    $|                      __byte_perm(pair<2*HB>(a,b),pair<6*HB>(a,b),0x5410));
    $|  }
    $|};
    $|template<int HB,int Groups>
    $|__device__ __forceinline__ void dot_mma_grouped_e4_u8(
    $|    const unsigned* __restrict__ tr,const unsigned char* __restrict__ hx_e4,
    $|    const __half* sv,B* y,int k,int n,int full,int shift,int os,
    $|    int cnt,const int* s_ri,const int* s_ds,const int* s_hs){
    $|  constexpr int words=HB*4;
    $|  const int warp=threadIdx.x>>5, wtid=threadIdx.x&31;
    $|  const int gid=wtid>>2, tig=wtid&3;
    $|  __shared__ float out_s[8][128];
    $|  __shared__ __align__(16) unsigned stage[4][2][4*words];
    $|  const int base_tile=blockIdx.x*8+warp*2;
    $|  const int nt=n/16;
    $|  const unsigned* first=tr+base_tile*words;
    $|  // Each warp owns 32 channels. Keep one accumulator for every
    $|  // group of eight members and walk K in the original order.
    $|  float d[Groups][2][4]={};
    $|  int offsets[Groups];
    $|  #pragma unroll
    $|  for(int g=0;g<Groups;g++){
    $|    int m=g*8+gid;
    $|    offsets[g]=m<cnt?s_hs[m]*k:-1;
    $|  }
    $|  // One warp stages two adjacent output tiles for both K16 halves.
    $|  // Each lane copies at most 16 bytes. The two stages never alias.
    $|  RoutedPacket<HB> packet(wtid);
    $|  const int stride=nt*words;
    $|  const int half_k=wtid>=words/2;
    $|  const int src=half_k*stride+4*(wtid-half_k*(words/2));
    $|  auto load=[&](int slot,int q){
    $|    if(wtid<words && q<k){
    $|      unsigned sm=__cvta_generic_to_shared(stage[warp][slot]+4*wtid);
    $|      const unsigned* gm=first+src+(q/16)*stride;
    $|      asm volatile("cp.async.cg.shared.global [%0],[%1],16;"::"r"(sm),"l"(gm):"memory");
    $|    }
    $|    asm volatile("cp.async.commit_group;":::"memory");
    $|  };
    $|  load(0,0);
    $|  #pragma unroll 1
    $|  for(int q=0;q<k;q+=32){
    $|    int slot=(q/32)&1;
    $|    load(1-slot,q+32);
    $|    asm volatile("cp.async.wait_group 1;":::"memory");
    $|    __syncwarp();
    $|    const unsigned* t=stage[warp][slot];
    $|    uint2 l0=packet.read(t),r0=packet.read(t+words);
    $|    uint2 l1=packet.read(t+2*words),r1=packet.read(t+3*words);
    $|    __syncwarp();
    $|    #pragma unroll
    $|    for(int g=0;g<Groups;g++){
    $|      uint2 v=offsets[g]<0?make_uint2(0,0):
    $|        __ldg(reinterpret_cast<const uint2*>(hx_e4+offsets[g]+q)+tig);
    $|      auto &a=d[g][0], &b=d[g][1];
    $|      asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
    $|        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
    $|        :"+f"(a[0]),"+f"(a[1]),"+f"(a[2]),"+f"(a[3])
    $|        :"r"(l0.x),"r"(l0.y),"r"(l1.x),"r"(l1.y),"r"(v.x),"r"(v.y));
    $|      asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
    $|        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
    $|        :"+f"(b[0]),"+f"(b[1]),"+f"(b[2]),"+f"(b[3])
    $|        :"r"(r0.x),"r"(r0.y),"r"(r1.x),"r"(r1.y),"r"(v.x),"r"(v.y));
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
    $|  #pragma unroll
    $|  for(int g=0;g<Groups;g++){
    $|    auto &a=d[g][0], &b=d[g][1];
    $|    flush(g*8,cnt-g*8,a[0],a[1],a[2],a[3],b[0],b[1],b[2],b[3]);
    $|  }
    $|}
    $|#endif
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
    $|template<bool TP,int HB,bool FP8=false>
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
    $|  dot_mma_wide<HB,4,false,FP8>(tr,hx,sv,y,k,n,gridDim.z,packed?0:shift,full);
    $|}
    $|#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    $|OP mat_32_e4_hb5(const char* b,const Matrix* m,const int* ids,const __half* x,B* y){project_mma32<false,5,true>(b,m,ids,x,y);}
    $|OP mat_32_e4_hb6(const char* b,const Matrix* m,const int* ids,const __half* x,B* y){project_mma32<false,6,true>(b,m,ids,x,y);}
    $|OP mat_32_e4_hb8(const char* b,const Matrix* m,const int* ids,const __half* x,B* y){project_mma32<false,8,true>(b,m,ids,x,y);}
    $|OP mat_32_e4_hb10(const char* b,const Matrix* m,const int* ids,const __half* x,B* y){project_mma32<false,10,true>(b,m,ids,x,y);}
    $|OP mat_32_e4_hb12(const char* b,const Matrix* m,const int* ids,const __half* x,B* y){project_mma32<false,12,true>(b,m,ids,x,y);}
    $|OP mat_tp_32_e4_hb5(const char* b,const Matrix* m,const int* ids,const __half* x,B* y,const Pair* p){project_mma32<true,5,true>(b,m,ids,x,y,p->rank);}
    $|OP mat_tp_32_e4_hb6(const char* b,const Matrix* m,const int* ids,const __half* x,B* y,const Pair* p){project_mma32<true,6,true>(b,m,ids,x,y,p->rank);}
    $|OP mat_tp_32_e4_hb8(const char* b,const Matrix* m,const int* ids,const __half* x,B* y,const Pair* p){project_mma32<true,8,true>(b,m,ids,x,y,p->rank);}
    $|OP mat_tp_32_e4_hb10(const char* b,const Matrix* m,const int* ids,const __half* x,B* y,const Pair* p){project_mma32<true,10,true>(b,m,ids,x,y,p->rank);}
    $|OP mat_tp_32_e4_hb12(const char* b,const Matrix* m,const int* ids,const __half* x,B* y,const Pair* p){project_mma32<true,12,true>(b,m,ids,x,y,p->rank);}
    $|#endif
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
