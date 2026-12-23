///|
/// Pure MoonBit AOT CUDA codegen for Blackwell (`sm_121a`) Tensor Core
/// prefill GEMMs (`mix_logits_mma16`, `f16mv_router_mma32`, `f16mv_tp_eng_mma32`,
/// `f16mv_mma32`) and vectorized prefill attention (`attend_prefill_u4`).
fn prefill_tc() -> String {
  let code =
    $|__device__ __forceinline__ unsigned f16x2_to_bf16x2(unsigned raw){
    $|  const __half* hp=reinterpret_cast<const __half*>(&raw);
    $|  __nv_bfloat162 b=__float22bfloat162_rn(make_float2(float(hp[0]),float(hp[1])));
    $|  return *reinterpret_cast<unsigned*>(&b);
    $|}
    $|// Tensor Core 32-row BF16 GEMM: Y[rows, M] = X[rows, K](BF16) * W[M, K]^T(FP16->BF16).
    $|// 4 warps (128 threads): each warp owns 16 outputs x 32 rows (4x m16n8k16).
    $|template<bool OutF32>
    $|__device__ __forceinline__ void tc_gemm_f16_bf16(
    $|    const B* __restrict__ x,const __half* __restrict__ w,void* y,
    $|    int k,int m_total,int out_stride,int out_shift,int total_rows){
    $|  const int warp=threadIdx.x>>5, lane=threadIdx.x&31;
    $|  const int gid=lane>>2, tig=lane&3;
    $|  const int m0=blockIdx.x*64+warp*16;
    $|  const int rbase=blockIdx.y*32;
    $|  if(m0>=m_total || rbase>=total_rows)return;
    $|  float d00=0.f,d01=0.f,d02=0.f,d03=0.f;
    $|  float d10=0.f,d11=0.f,d12=0.f,d13=0.f;
    $|  float d20=0.f,d21=0.f,d22=0.f,d23=0.f;
    $|  float d30=0.f,d31=0.f,d32=0.f,d33=0.f;
    $|  const __half* w0=(m0+gid<m_total)?(w+(long long)(m0+gid)*k):nullptr;
    $|  const __half* w1=(m0+gid+8<m_total)?(w+(long long)(m0+gid+8)*k):nullptr;
    $|  const B* x0=(rbase+gid<total_rows)?(x+(long long)(rbase+gid)*k):nullptr;
    $|  const B* x1=(rbase+8+gid<total_rows)?(x+(long long)(rbase+8+gid)*k):nullptr;
    $|  const B* x2=(rbase+16+gid<total_rows)?(x+(long long)(rbase+16+gid)*k):nullptr;
    $|  const B* x3=(rbase+24+gid<total_rows)?(x+(long long)(rbase+24+gid)*k):nullptr;
    $|  #pragma unroll 2
    $|  for(int i=0;i<k;i+=16){
    $|    unsigned a0=w0?f16x2_to_bf16x2(__ldg(reinterpret_cast<const unsigned*>(w0+i+2*tig))):0u;
    $|    unsigned a1=w1?f16x2_to_bf16x2(__ldg(reinterpret_cast<const unsigned*>(w1+i+2*tig))):0u;
    $|    unsigned a2=w0?f16x2_to_bf16x2(__ldg(reinterpret_cast<const unsigned*>(w0+i+2*tig+8))):0u;
    $|    unsigned a3=w1?f16x2_to_bf16x2(__ldg(reinterpret_cast<const unsigned*>(w1+i+2*tig+8))):0u;
    $|    unsigned b00=x0?__ldg(reinterpret_cast<const unsigned*>(x0+i+2*tig)):0u;
    $|    unsigned b01=x0?__ldg(reinterpret_cast<const unsigned*>(x0+i+2*tig+8)):0u;
    $|    unsigned b10=x1?__ldg(reinterpret_cast<const unsigned*>(x1+i+2*tig)):0u;
    $|    unsigned b11=x1?__ldg(reinterpret_cast<const unsigned*>(x1+i+2*tig+8)):0u;
    $|    unsigned b20=x2?__ldg(reinterpret_cast<const unsigned*>(x2+i+2*tig)):0u;
    $|    unsigned b21=x2?__ldg(reinterpret_cast<const unsigned*>(x2+i+2*tig+8)):0u;
    $|    unsigned b30=x3?__ldg(reinterpret_cast<const unsigned*>(x3+i+2*tig)):0u;
    $|    unsigned b31=x3?__ldg(reinterpret_cast<const unsigned*>(x3+i+2*tig+8)):0u;
    $|    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};":"+f"(d00),"+f"(d01),"+f"(d02),"+f"(d03):"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b00),"r"(b01));
    $|    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};":"+f"(d10),"+f"(d11),"+f"(d12),"+f"(d13):"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b10),"r"(b11));
    $|    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};":"+f"(d20),"+f"(d21),"+f"(d22),"+f"(d23):"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b20),"r"(b21));
    $|    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};":"+f"(d30),"+f"(d31),"+f"(d32),"+f"(d33):"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b30),"r"(b31));
    $|  }
    $|  auto store=[&](int rb,float v0,float v1,float v2,float v3){
    $|    int r0=rb+2*tig, r1=r0+1;
    $|    if constexpr(OutF32){
    $|      float* dst=reinterpret_cast<float*>(y);
    $|      if(r0<total_rows && m0+gid<m_total)dst[(long long)r0*out_stride+out_shift+m0+gid]=v0;
    $|      if(r1<total_rows && m0+gid<m_total)dst[(long long)r1*out_stride+out_shift+m0+gid]=v1;
    $|      if(r0<total_rows && m0+gid+8<m_total)dst[(long long)r0*out_stride+out_shift+m0+gid+8]=v2;
    $|      if(r1<total_rows && m0+gid+8<m_total)dst[(long long)r1*out_stride+out_shift+m0+gid+8]=v3;
    $|    }else{
    $|      B* dst=reinterpret_cast<B*>(y);
    $|      if(r0<total_rows && m0+gid<m_total)dst[(long long)r0*out_stride+out_shift+m0+gid]=B(v0);
    $|      if(r1<total_rows && m0+gid<m_total)dst[(long long)r1*out_stride+out_shift+m0+gid]=B(v1);
    $|      if(r0<total_rows && m0+gid+8<m_total)dst[(long long)r0*out_stride+out_shift+m0+gid+8]=B(v2);
    $|      if(r1<total_rows && m0+gid+8<m_total)dst[(long long)r1*out_stride+out_shift+m0+gid+8]=B(v3);
    $|    }
    $|  };
    $|  store(rbase,d00,d01,d02,d03);
    $|  store(rbase+8,d10,d11,d12,d13);
    $|  store(rbase+16,d20,d21,d22,d23);
    $|  store(rbase+24,d30,d31,d32,d33);
    $|}
    $|OP f16mv_router_mma32(const B* x,const __half* w,float* y,const int* tok){
    $|  tc_gemm_f16_bf16<true>(x,w,y,H,384,384,0,tok[3]);
    $|}
    $|OP f16mv_tp_eng_mma32(const B* x,const __half* w,B* y,const Pair* p,const int* tok){
    $|  tc_gemm_f16_bf16<false>(x,w,y,6144,12800,25600,int(p->rank)*12800,tok[3]);
    $|}
    $|OP f16mv_mma32(const B* x,const __half* w,B* y,const int* tok){
    $|  int gx=gridDim.x;
    $|  int m=gx==8?512:gx==2?128:32;
    $|  int k=gx==2?512:H;
    $|  tc_gemm_f16_bf16<false>(x,w,y,k,m,m,0,tok[3]);
    $|}
    $|// Tensor Core 16-row mix_logits: 4 warps = 2 M-tiles (0..15, 16..23) x 2 N-groups (0..7, 8..15).
    $|// Computes exact FP32 squared norm p[row*25+24] in the same pass with zero extra x reads.
    $|template<bool Packed>
    $|__device__ __forceinline__ void mix_tc16(const B* __restrict__ x,const float* fn,const uint2* packed,float* p,const int* tok){
    $|  const int warp=threadIdx.x>>5, lane=threadIdx.x&31;
    $|  const int gid=lane>>2, tig=lane&3;
    $|  const int mw=warp&1, nw=warp>>1;
    $|  const int m0=mw*16, r0=blockIdx.y*16+nw*8;
    $|  const int total_rows=tok[3];
    $|  if(r0>=total_rows)return;
    $|  float d0=0.f,d1=0.f,d2=0.f,d3=0.f, sq=0.f;
    $|  const float* f0=(!Packed && m0+gid<24)?(fn+(long long)(m0+gid)*(4*H)):nullptr;
    $|  const float* f1=(!Packed && m0+gid+8<24)?(fn+(long long)(m0+gid+8)*(4*H)):nullptr;
    $|  const B* xr=(r0+gid<total_rows)?(x+(long long)(r0+gid)*(4*H)):nullptr;
    $|  #pragma unroll 8
    $|  for(int i=0;i<4*H;i+=16){
    $|    unsigned a0=0u,a1=0u,a2=0u,a3=0u;
    $|    if constexpr(Packed){
    $|      const uint2* q=packed+((2*mw)*(4*H/16)+i/16)*32+lane;
    $|      uint2 lo=__ldg(q);
    $|      a0=lo.x;a2=lo.y;
    $|      if(!mw){
    $|        uint2 hi=__ldg(q+(4*H/16)*32);
    $|        a1=hi.x;a3=hi.y;
    $|      }
    $|    }else{
    $|      if(f0){
    $|        __nv_bfloat162 h0=__float22bfloat162_rn(make_float2(__ldg(f0+i+2*tig),__ldg(f0+i+2*tig+1)));
    $|        __nv_bfloat162 h2=__float22bfloat162_rn(make_float2(__ldg(f0+i+2*tig+8),__ldg(f0+i+2*tig+9)));
    $|        a0=*reinterpret_cast<unsigned*>(&h0);
    $|        a2=*reinterpret_cast<unsigned*>(&h2);
    $|      }
    $|      if(f1){
    $|        __nv_bfloat162 h1=__float22bfloat162_rn(make_float2(__ldg(f1+i+2*tig),__ldg(f1+i+2*tig+1)));
    $|        __nv_bfloat162 h3=__float22bfloat162_rn(make_float2(__ldg(f1+i+2*tig+8),__ldg(f1+i+2*tig+9)));
    $|        a1=*reinterpret_cast<unsigned*>(&h1);
    $|        a3=*reinterpret_cast<unsigned*>(&h3);
    $|      }
    $|    }
    $|    unsigned b0=0u,b1=0u;
    $|    if(xr){
    $|      b0=__ldg(reinterpret_cast<const unsigned*>(xr+i+2*tig));
    $|      b1=__ldg(reinterpret_cast<const unsigned*>(xr+i+2*tig+8));
    $|      if(mw==0){
    $|        const B* p0=reinterpret_cast<const B*>(&b0);
    $|        const B* p1=reinterpret_cast<const B*>(&b1);
    $|        float x0=float(p0[0]),x1=float(p0[1]),x2=float(p1[0]),x3=float(p1[1]);
    $|        sq+=x0*x0+x1*x1+x2*x2+x3*x3;
    $|      }
    $|    }
    $|    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};":"+f"(d0),"+f"(d1),"+f"(d2),"+f"(d3):"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
    $|  }
    $|  int ra=r0+2*tig, rb=ra+1;
    $|  if(ra<total_rows && m0+gid<24)p[ra*25+m0+gid]=d0;
    $|  if(rb<total_rows && m0+gid<24)p[rb*25+m0+gid]=d1;
    $|  if(ra<total_rows && m0+gid+8<24)p[ra*25+m0+gid+8]=d2;
    $|  if(rb<total_rows && m0+gid+8<24)p[rb*25+m0+gid+8]=d3;
    $|  if(mw==0){
    $|    sq+=__shfl_xor_sync(0xffffffff,sq,1);
    $|    sq+=__shfl_xor_sync(0xffffffff,sq,2);
    $|    if(tig==0 && r0+gid<total_rows)p[(r0+gid)*25+24]=sq;
    $|  }
    $|}
    $|OP mix_logits_mma16(const B* __restrict__ x,const float* __restrict__ fn,float* p,const int* tok){
    $|  mix_tc16<false>(x,fn,nullptr,p,tok);
    $|}
    $|OP mix_bf16_mma16(const B* x,const uint2* fn,float* p,const int* tok){
    $|  mix_tc16<true>(x,nullptr,fn,p,tok);
    $|}
    $|// 48-CTA (3 groups x 16 K-splits, 1 warp/CTA) BF16 Tensor Core decode mix_logits (rows <= 6).
    $|OP mix_bf16_dec_split16(const B* __restrict__ x,const uint2* __restrict__ packed,float* p_tmp,const int* tok){
    $|  const int lane=threadIdx.x&31, gid=lane>>2, tig=lane&3;
    $|  const int grp=blockIdx.x, part=blockIdx.y;
    $|  const int total_rows=tok[3];
    $|  const int k_start=part*80, k_end=k_start+80;
    $|  float d0=0.f,d1=0.f,d2=0.f,d3=0.f,sq=0.f;
    $|  const B* xr=(gid<total_rows)?(x+(long long)gid*(4*H)):nullptr;
    $|  const uint2* qp=packed+grp*(4*H/16)*32+lane;
    $|  #pragma unroll 4
    $|  for(int kt=k_start;kt<k_end;kt++){
    $|    uint2 lo=__ldg(qp+kt*32);
    $|    unsigned b0=0u,b1=0u;
    $|    if(xr){
    $|      int i=kt*16;
    $|      b0=__ldg(reinterpret_cast<const unsigned*>(xr+i+2*tig));
    $|      b1=__ldg(reinterpret_cast<const unsigned*>(xr+i+2*tig+8));
    $|      if(grp==0){
    $|        const B* p0=reinterpret_cast<const B*>(&b0);
    $|        const B* p1=reinterpret_cast<const B*>(&b1);
    $|        float x0=float(p0[0]),x1=float(p0[1]),x2=float(p1[0]),x3=float(p1[1]);
    $|        sq+=x0*x0+x1*x1+x2*x2+x3*x3;
    $|      }
    $|    }
    $|    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
    $|      :"+f"(d0),"+f"(d1),"+f"(d2),"+f"(d3):"r"(lo.x),"r"(0u),"r"(lo.y),"r"(0u),"r"(b0),"r"(b1));
    $|  }
    $|  float* dst=p_tmp+part*(6*25);
    $|  int ra=2*tig, rb=ra+1;
    $|  if(ra<total_rows)dst[ra*25+grp*8+gid]=d0;
    $|  if(rb<total_rows)dst[rb*25+grp*8+gid]=d1;
    $|  if(grp==0){
    $|    sq+=__shfl_xor_sync(0xffffffff,sq,1);
    $|    sq+=__shfl_xor_sync(0xffffffff,sq,2);
    $|    if(tig==0 && gid<total_rows)dst[gid*25+24]=sq;
    $|  }
    $|}
    $|OP mix_split16(const float* base,const float* scale,const float* p_tmp,float* p){
    $|  int r=blockIdx.y;
    $|  p+=r*25;
    $|  int lane=threadIdx.x;
    $|  if(lane<25){
    $|    float s=0.f;
    $|    #pragma unroll
    $|    for(int k=0;k<16;k++)s+=p_tmp[(k*6+r)*25+lane];
    $|    p[lane]=s;
    $|  }
    $|  __syncwarp();
    $|  float inv=rsqrtf(p[24]/(4*H)+1.e-20f);
    $|  if(lane<24){
    $|    int j=lane;
    $|    float z=p[j]*inv*scale[j<4?0:j<8?1:2]+base[j];
    $|    p[j]=j<4?sig(z)+1.e-6f:j<8?2*sig(z):z;
    $|  }
    $|  __syncwarp();
    $|  if(lane>=16)return;
    $|  int row=lane&12, col=lane&3;
    $|  float v=p[8+lane],peak=-INFINITY;
    $|  #pragma unroll
    $|  for(int j=0;j<4;j++)peak=fmaxf(peak,__shfl_sync(65535,v,row+j));
    $|  v=expf(v-peak);
    $|  float sum=0.f;
    $|  #pragma unroll
    $|  for(int j=0;j<4;j++)sum+=__shfl_sync(65535,v,row+j);
    $|  v=v/sum+1.e-6f;
    $|  #pragma unroll 2
    $|  for(int k=0;k<39;k++){
    $|    float den=1.e-6f;
    $|    #pragma unroll
    $|    for(int j=0;j<4;j++)den+=__shfl_sync(65535,v,(k&1)?row+j:col+4*j);
    $|    v/=den;
    $|  }
    $|  p[8+lane]=v;
    $|}
    $|// Vectorized uint4 prefill attention (rows >= 32 only; decode keeps exact serial attend).
    $|OP attend_prefill_u4(const int* t,B* q,const B* window,const B* pooled,const float* sink,const int* sel,B* out){
    $|  t+=blockIdx.y*4;q+=(long long)blockIdx.y*32768;out+=(long long)blockIdx.y*32768;sel+=blockIdx.y*512;
    $|  const int pos=t[1],ratio=t[2],h=blockIdx.x,tid=threadIdx.x;
    $|  if((t[0]>>20) && h/32!=(t[0]>>20)-1)return;
    $|  const int nw=min(pos+1,128),nc=ratio?(pos+1)/ratio:0,n=nw+min(nc,512);
    $|  __shared__ int offsets[640];
    $|  FOR(j,n)offsets[j]=512*(j<nw?((j+128*((pos-j)/128))&1023):nc>512?sel[j-nw]:j-nw);
    $|  __shared__ float weights[640];
    $|  __shared__ float query[512];
    $|  B* x=q+512*h;
    $|  if(tid<32)rotate_pair(x,tid,pos,ratio>0);
    $|  __syncthreads();
    $|  FOR(i,512)query[i]=float(x[i]);
    $|  __syncthreads();
    $|  int lane=tid&31;
    $|  for(int j=tid>>5;j<n;j+=8){
    $|    const uint4* key4=reinterpret_cast<const uint4*>((j<nw?window:pooled)+offsets[j]);
    $|    float d=0.f;
    $|    uint4 kv0=__ldg(key4+lane), kv1=__ldg(key4+lane+32);
    $|    const B* kp0=reinterpret_cast<const B*>(&kv0);
    $|    const B* kp1=reinterpret_cast<const B*>(&kv1);
    $|    int b0=lane*8, b1=(lane+32)*8;
    $|    #pragma unroll
    $|    for(int q=0;q<8;q++)d=fmaf(query[b0+q],float(kp0[q]),d);
    $|    #pragma unroll
    $|    for(int q=0;q<8;q++)d=fmaf(query[b1+q],float(kp1[q]),d);
    $|    for(int s=16;s;s>>=1)d+=__shfl_xor_sync(0xffffffff,d,s);
    $|    if(!lane)weights[j]=d*0.044194173824f;
    $|  }
    $|  __syncthreads();
    $|  __shared__ float partial[8],den;
    $|  float peak=sink[h];FOR(j,n)peak=fmaxf(peak,weights[j]);
    $|  for(int d=16;d;d>>=1)peak=fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,d));
    $|  if(!lane)partial[tid>>5]=peak;
    $|  __syncthreads();
    $|  peak=partial[tid&7];
    $|  for(int d=4;d;d>>=1)peak=fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,d));
    $|  FOR(j,n)weights[j]=expf(weights[j]-peak);
    $|  __syncthreads();
    $|  if(!tid){
    $|    float sum=expf(sink[h]-peak);
    $|    for(int j=0;j<n;j++)sum+=weights[j];
    $|    den=sum;
    $|  }
    $|  __syncthreads();
    $|  FOR(j,n)weights[j]/=den;
    $|  __syncthreads();
    $|  __shared__ float pv_s[3][512];
    $|  int grp=tid>>6, col=tid&63;
    $|  float z0=0.f,z1=0.f,z2=0.f,z3=0.f,z4=0.f,z5=0.f,z6=0.f,z7=0.f;
    $|  for(int j=grp;j<n;j+=4){
    $|    float w=weights[j];
    $|    uint4 kv=__ldg(reinterpret_cast<const uint4*>((j<nw?window:pooled)+offsets[j])+col);
    $|    const B* kp=reinterpret_cast<const B*>(&kv);
    $|    z0=fmaf(w,float(kp[0]),z0);z1=fmaf(w,float(kp[1]),z1);
    $|    z2=fmaf(w,float(kp[2]),z2);z3=fmaf(w,float(kp[3]),z3);
    $|    z4=fmaf(w,float(kp[4]),z4);z5=fmaf(w,float(kp[5]),z5);
    $|    z6=fmaf(w,float(kp[6]),z6);z7=fmaf(w,float(kp[7]),z7);
    $|  }
    $|  int base=col*8;
    $|  if(grp>0){
    $|    float* dst=pv_s[grp-1]+base;
    $|    dst[0]=z0;dst[1]=z1;dst[2]=z2;dst[3]=z3;dst[4]=z4;dst[5]=z5;dst[6]=z6;dst[7]=z7;
    $|  }
    $|  __syncthreads();
    $|  B* y=out+512*h;
    $|  if(grp==0){
    $|    const float* s0=pv_s[0]+base;
    $|    const float* s1=pv_s[1]+base;
    $|    const float* s2=pv_s[2]+base;
    $|    y[base+0]=B(z0+s0[0]+s1[0]+s2[0]);y[base+1]=B(z1+s0[1]+s1[1]+s2[1]);
    $|    y[base+2]=B(z2+s0[2]+s1[2]+s2[2]);y[base+3]=B(z3+s0[3]+s1[3]+s2[3]);
    $|    y[base+4]=B(z4+s0[4]+s1[4]+s2[4]);y[base+5]=B(z5+s0[5]+s1[5]+s2[5]);
    $|    y[base+6]=B(z6+s0[6]+s1[6]+s2[6]);y[base+7]=B(z7+s0[7]+s1[7]+s2[7]);
    $|  }
    $|  __syncthreads();
    $|  if(tid<32)rotate_pair(y,tid,-pos,ratio>0);
    $|}
    $|// === EXL3 Dequant-Once-Per-Layer + 64-Row Pure Tensor Core Prefill GEMM ===
    $|// Decodes EXL3 tiles once into MMA-lane-ordered uint4 FP16 scratch (w_f16),
    $|// then multiplies 64 rows/CTA with zero EXL3 bit-unpacking (100% bit-exact with dot_mma!).
    $|template<int HB>
    $|__device__ __forceinline__ void exl3_dequant_impl(
    $|    const unsigned* __restrict__ tr,uint4* __restrict__ dst,int nt_full,int nt_local,int offset_tiles){
    $|  constexpr int words=HB*4;
    $|  int warp=threadIdx.x>>5, lane=threadIdx.x&31;
    $|  int tile=blockIdx.x*4+warp;
    $|  if(tile>=nt_local)return;
    $|  int ki=blockIdx.y;
    $|  const unsigned* t=tr+((long long)ki*nt_full+(offset_tiles+tile))*words;
    $|  unsigned frag[4];
    $|  Packet<HB>(t,lane).fragments(frag);
    $|  dst[((long long)ki*nt_local+tile)*32+lane]=make_uint4(frag[0],frag[2],frag[1],frag[3]);
    $|}
    $|template<int HB,bool TP=false,bool IsWo=false>
    $|__device__ __forceinline__ void dequant_dense(const char* base,const Matrix* m,uint4* w_f16,int rank=0){
    $|  int s=blockIdx.z;
    $|  if(TP && gridDim.z==8 && s/4!=rank)return;
    $|  Matrix d=m[s];
    $|  if(d.tr<0)return;
    $|  int nt_local=gridDim.x*4;
    $|  int nt_full=(TP && gridDim.z==1 && !IsWo && nt_local==1024)?2048:nt_local;
    $|  int off_t=(TP && gridDim.z==1 && !IsWo && nt_local==1024)?rank*1024:0;
    $|  const unsigned* tr=reinterpret_cast<const unsigned*>(base+d.tr);
    $|  if constexpr(IsWo){
    $|    tr+=(long long)(rank*4096)*H*HB/64;
    $|  }
    $|  int local_s=(TP && gridDim.z==8)?(s&3):s;
    $|  uint4* dst=w_f16+(long long)local_s*gridDim.y*nt_local*32;
    $|  exl3_dequant_impl<HB>(tr,dst,nt_full,nt_local,off_t);
    $|}
    $|OP dequant_dense_hb5(const char* b,const Matrix* m,uint4* w,const Pair* p){dequant_dense<5,false,false>(b,m,w,p->rank);}
    $|OP dequant_dense_hb6(const char* b,const Matrix* m,uint4* w,const Pair* p){dequant_dense<6,false,false>(b,m,w,p->rank);}
    $|OP dequant_dense_hb8(const char* b,const Matrix* m,uint4* w,const Pair* p){dequant_dense<8,false,false>(b,m,w,p->rank);}
    $|OP dequant_dense_hb10(const char* b,const Matrix* m,uint4* w,const Pair* p){dequant_dense<10,false,false>(b,m,w,p->rank);}
    $|OP dequant_dense_hb12(const char* b,const Matrix* m,uint4* w,const Pair* p){dequant_dense<12,false,false>(b,m,w,p->rank);}
    $|OP dequant_tp_hb5(const char* b,const Matrix* m,uint4* w,const Pair* p){dequant_dense<5,true,false>(b,m,w,p->rank);}
    $|OP dequant_tp_hb6(const char* b,const Matrix* m,uint4* w,const Pair* p){dequant_dense<6,true,false>(b,m,w,p->rank);}
    $|OP dequant_tp_hb8(const char* b,const Matrix* m,uint4* w,const Pair* p){dequant_dense<8,true,false>(b,m,w,p->rank);}
    $|OP dequant_tp_hb10(const char* b,const Matrix* m,uint4* w,const Pair* p){dequant_dense<10,true,false>(b,m,w,p->rank);}
    $|OP dequant_tp_hb12(const char* b,const Matrix* m,uint4* w,const Pair* p){dequant_dense<12,true,false>(b,m,w,p->rank);}
    $|OP dequant_wo_hb5(const char* b,const Matrix* m,uint4* w,const Pair* p){dequant_dense<5,true,true>(b,m,w,p->rank);}
    $|OP dequant_wo_hb6(const char* b,const Matrix* m,uint4* w,const Pair* p){dequant_dense<6,true,true>(b,m,w,p->rank);}
    $|OP dequant_wo_hb8(const char* b,const Matrix* m,uint4* w,const Pair* p){dequant_dense<8,true,true>(b,m,w,p->rank);}
    $|OP dequant_wo_hb10(const char* b,const Matrix* m,uint4* w,const Pair* p){dequant_dense<10,true,true>(b,m,w,p->rank);}
    $|OP dequant_wo_hb12(const char* b,const Matrix* m,uint4* w,const Pair* p){dequant_dense<12,true,true>(b,m,w,p->rank);}
    $|// Pure FP16 Tensor Core GEMM consuming w_f16: 4 warps = 128 threads, 64 rows/CTA (8x m16n8k16 per weight load!).
    $|template<bool Partial=false>
    $|__device__ __forceinline__ void gemm_wf16_64(
    $|    const uint4* __restrict__ w_f16,const __half* __restrict__ hx,
    $|    const __half* sv,B* y,int k,int n_local,int hx_stride,int out_stride,int full_n){
    $|  const int warp=threadIdx.x>>5, lane=threadIdx.x&31;
    $|  const int gid=lane>>2, tig=lane&3;
    $|  const int nt=n_local/16;
    $|  const int base_tile=blockIdx.x*8+warp*2;
    $|  const long long row_hx=(long long)hx_stride*k;
    $|  __shared__ float out_s[8][128];
    $|  __shared__ float tmp[128];
    $|  int r0=2*tig, r1=r0+1, c=blockIdx.x*128+threadIdx.x;
    $|  // Process two 32-row halves back-to-back (64 rows total, <= 64 regs, 0 stack!).
    $|  for(int half=0;half<2;half++){
    $|    int r_off=half*32;
    $|    float d[4][2][4]={};
    $|    const __half* hxr[4];
    $|    #pragma unroll
    $|    for(int g=0;g<4;g++)hxr[g]=hx+(long long)(r_off+g*8+gid)*row_hx;
    $|    for(int i=0;i<k;i+=16){
    $|      const uint4* wp=w_f16+((long long)(i>>4)*nt+base_tile)*32+lane;
    $|      uint4 aL=__ldg(wp), aR=__ldg(wp+32);
    $|      #pragma unroll
    $|      for(int g=0;g<4;g++){
    $|        unsigned b0=__ldg(reinterpret_cast<const unsigned*>(hxr[g]+i+2*tig));
    $|        unsigned b1=__ldg(reinterpret_cast<const unsigned*>(hxr[g]+i+2*tig+8));
    $|        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};":"+f"(d[g][0][0]),"+f"(d[g][0][1]),"+f"(d[g][0][2]),"+f"(d[g][0][3]):"r"(aL.x),"r"(aL.y),"r"(aL.z),"r"(aL.w),"r"(b0),"r"(b1));
    $|        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};":"+f"(d[g][1][0]),"+f"(d[g][1][1]),"+f"(d[g][1][2]),"+f"(d[g][1][3]):"r"(aR.x),"r"(aR.y),"r"(aR.z),"r"(aR.w),"r"(b0),"r"(b1));
    $|      }
    $|    }
    $|    #pragma unroll
    $|    for(int g=0;g<4;g++){
    $|      __syncthreads();
    $|      #pragma unroll
    $|      for(int ti=0;ti<2;ti++){
    $|        int c0=(warp*2+ti)*16+gid;
    $|        out_s[r0][c0]=d[g][ti][0];out_s[r0][c0+8]=d[g][ti][2];
    $|        out_s[r1][c0]=d[g][ti][1];out_s[r1][c0+8]=d[g][ti][3];
    $|      }
    $|      __syncthreads();
    $|      #pragma unroll
    $|      for(int r=0;r<8;r++){
    $|        int gr=r_off+g*8+r;
    $|        if constexpr(Partial){
    $|          reinterpret_cast<float*>(y)[(long long)gr*full_n+c]=out_s[r][threadIdx.x];
    $|        }else{
    $|          float v=wht(out_s[r][threadIdx.x],tmp);
    $|          y[(long long)gr*out_stride*full_n+c]=B((v*(1.f/128.f))*float(__ldg(sv+c)));
    $|        }
    $|      }
    $|    }
    $|  }
    $|}
    $|OP mat_wf16_64(const char* base,const Matrix* m,const uint4* w_f16,const __half* hx,B* y,const Pair* p){
    $|  int s=blockIdx.z, rank=p->rank;
    $|  if(gridDim.z==8 && s/4!=rank)return;
    $|  Matrix d=m[s];
    $|  if(d.tr<0)return;
    $|  int n_local=gridDim.x*128;
    $|  int is_wqb=(gridDim.z==1 && n_local==16384);
    $|  int k=(gridDim.z==8)?4096:(n_local==4096||is_wqb)?1280:H;
    $|  int full_n=is_wqb?32768:n_local;
    $|  int shift=is_wqb?rank*16384:0;
    $|  int row=blockIdx.y*64, slot=row*gridDim.z+s;
    $|  int local_s=(gridDim.z==8)?(s&3):s;
    $|  const uint4* wp=w_f16+(long long)local_s*(k/16)*(n_local/16)*32;
    $|  const __half* sv=reinterpret_cast<const __half*>(base+d.sv)+shift;
    $|  gemm_wf16_64<false>(wp,hx+(long long)slot*k,sv,y+(long long)slot*full_n+shift,k,n_local,gridDim.z,gridDim.z,full_n);
    $|}
    $|OP mat_wo_wf16_64(const uint4* w_f16,const __half* hx,B* out,const Pair* p){
    $|  int shift=p->rank*4096;
    $|  gemm_wf16_64<true>(w_f16,hx+(long long)blockIdx.y*64*8192+shift,nullptr,out+(long long)blockIdx.y*64*H*2,4096,H,2,1,H);
    $|}
  code
}
