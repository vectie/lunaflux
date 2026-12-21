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
    $|OP mix_logits_mma16(const B* __restrict__ x,const float* __restrict__ fn,float* p,const int* tok){
    $|  const int warp=threadIdx.x>>5, lane=threadIdx.x&31;
    $|  const int gid=lane>>2, tig=lane&3;
    $|  const int mw=warp&1, nw=warp>>1;
    $|  const int m0=mw*16, r0=blockIdx.y*16+nw*8;
    $|  const int total_rows=tok[3];
    $|  if(r0>=total_rows)return;
    $|  float d0=0.f,d1=0.f,d2=0.f,d3=0.f, sq=0.f;
    $|  const float* f0=(m0+gid<24)?(fn+(long long)(m0+gid)*(4*H)):nullptr;
    $|  const float* f1=(m0+gid+8<24)?(fn+(long long)(m0+gid+8)*(4*H)):nullptr;
    $|  const B* xr=(r0+gid<total_rows)?(x+(long long)(r0+gid)*(4*H)):nullptr;
    $|  #pragma unroll 2
    $|  for(int i=0;i<4*H;i+=16){
    $|    unsigned a0=0u,a1=0u,a2=0u,a3=0u;
    $|    if(f0){
    $|      __nv_bfloat162 h0=__float22bfloat162_rn(make_float2(__ldg(f0+i+2*tig),__ldg(f0+i+2*tig+1)));
    $|      __nv_bfloat162 h2=__float22bfloat162_rn(make_float2(__ldg(f0+i+2*tig+8),__ldg(f0+i+2*tig+9)));
    $|      a0=*reinterpret_cast<unsigned*>(&h0);
    $|      a2=*reinterpret_cast<unsigned*>(&h2);
    $|    }
    $|    if(f1){
    $|      __nv_bfloat162 h1=__float22bfloat162_rn(make_float2(__ldg(f1+i+2*tig),__ldg(f1+i+2*tig+1)));
    $|      __nv_bfloat162 h3=__float22bfloat162_rn(make_float2(__ldg(f1+i+2*tig+8),__ldg(f1+i+2*tig+9)));
    $|      a1=*reinterpret_cast<unsigned*>(&h1);
    $|      a3=*reinterpret_cast<unsigned*>(&h3);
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
  code
}
