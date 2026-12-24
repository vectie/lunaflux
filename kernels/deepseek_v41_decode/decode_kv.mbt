///|
/// Pure MoonBit AOT CUDA codegen for decode Attention + KV optimizations:
/// 1. Blackwell PDL (Programmatic Dependent Launch) helpers (`sm_90+`).
/// 2. 1-pass online-softmax Split-KV decode attention (`attend_decode_splitkv` +
///    `attend_decode_splitkv_merge`) reading shared K=V ONCE instead of twice.
/// 3. Opt-in FP8 KV cache (`save_kv_fp8`, `attend_decode_splitkv_fp8`) and
///    FP8 indexer keys (`index_key_fp8`, `index_score_fp8`), halving KV/indexer bandwidth.
fn decode_kv() -> String {
  let code =
    $|// Blackwell / Hopper Programmatic Dependent Launch (PDL) primitives.
    $|__device__ __forceinline__ void pdl_trigger(){
    $|#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    $|  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    $|#endif
    $|}
    $|__device__ __forceinline__ void pdl_wait(){
    $|#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    $|  asm volatile("griddepcontrol.wait;" ::: "memory");
    $|#endif
    $|}
    $|// 1-pass Split-KV online-softmax decode attention (4 heads/CTA, grid_x = 8 * S, grid_y = rows).
    $|// Reads each shared K=V vector ONCE instead of twice (2x lower KV DRAM bandwidth).
    $|// Split layout in kv_split_buf: [row][split][head_local (0..31)] -> 514 floats: {m, l, acc[512]}.
    $|OP attend_decode_splitkv(
    $|    const int* t,B* q,const B* window,const B* pooled,const int* sel,float* split_buf){
    $|  const int row=blockIdx.y, tid=threadIdx.x, lane=tid&31;
    $|  const int num_splits=gridDim.x>>3;
    $|  const int hblk=blockIdx.x&7, sp=blockIdx.x>>3;
    $|  const int* tr=t+row*4;
    $|  const int h0=4*hblk+32*((tr[0]>>20)-1), pos=tr[1], ratio=tr[2];
    $|  const int nw=min(pos+1,128), nc=ratio?(pos+1)/ratio:0, n=nw+min(nc,512);
    $|  const int chunk=(n+num_splits-1)/num_splits;
    $|  const int j_start=sp*chunk, j_end=min(j_start+chunk,n);
    $|  B* x=q+(long long)row*32768+h0*512;
    $|  // Rotate Q only in split 0 (merge reads rotated Q? No, all splits need rotated Q;
    $|  // rotate into shared memory locally without mutating global q to avoid inter-CTA races!).
    $|  __shared__ float query[4][512];
    $|  #pragma unroll
    $|  for(int a=0;a<4;a++){
    $|    FOR(i,512)query[a][i]=float(__ldg(x+a*512+i));
    $|  }
    $|  __syncthreads();
    $|  if(tid<128){
    $|    int a=tid>>5, j=lane;
    $|    bool compressed=ratio>0;
    $|    float r=powf(compressed?160000.f:10000.f,-float(j)/32.f);
    $|    if(compressed)r*=1.f-(15.f/16.f)*fminf(1.f,fmaxf(0.f,(j-15.f)/10.f));
    $|    float s,c; sincosf(pos*r,&s,&c);
    $|    int i=448+2*j;
    $|    float qx=query[a][i], qy=query[a][i+1];
    $|    query[a][i]=float(B(c*qx-s*qy));
    $|    query[a][i+1]=float(B(c*qy+s*qx));
    $|  }
    $|  __syncthreads();
    $|  const int* sel_r=sel+(long long)row*512;
    $|  float m0=-INFINITY,m1=-INFINITY,m2=-INFINITY,m3=-INFINITY;
    $|  float l0=0.f,l1=0.f,l2=0.f,l3=0.f;
    $|  float a00=0.f,a01=0.f,a10=0.f,a11=0.f,a20=0.f,a21=0.f,a30=0.f,a31=0.f;
    $|  __shared__ float s_dot[4][8];
    $|  for(int j=j_start;j<j_end;j++){
    $|    int off=512*(j<nw?((j+128*((pos-j)/128))&1023):(nc>512?sel_r[j-nw]:j-nw));
    $|    const B* kv=(j<nw?window:pooled)+off;
    $|    float k0=float(__ldg(kv+tid)), k1=float(__ldg(kv+tid+256));
    $|    float d0=fmaf(query[0][tid],k0,query[0][tid+256]*k1);
    $|    float d1=fmaf(query[1][tid],k0,query[1][tid+256]*k1);
    $|    float d2=fmaf(query[2][tid],k0,query[2][tid+256]*k1);
    $|    float d3=fmaf(query[3][tid],k0,query[3][tid+256]*k1);
    $|    for(int s=16;s;s>>=1){
    $|      d0+=__shfl_xor_sync(0xffffffff,d0,s);
    $|      d1+=__shfl_xor_sync(0xffffffff,d1,s);
    $|      d2+=__shfl_xor_sync(0xffffffff,d2,s);
    $|      d3+=__shfl_xor_sync(0xffffffff,d3,s);
    $|    }
    $|    if(!lane){
    $|      int w=tid>>5;
    $|      s_dot[0][w]=d0; s_dot[1][w]=d1; s_dot[2][w]=d2; s_dot[3][w]=d3;
    $|    }
    $|    __syncthreads();
    $|    float sc0=0.f,sc1=0.f,sc2=0.f,sc3=0.f;
    $|    #pragma unroll
    $|    for(int w=0;w<8;w++){
    $|      sc0+=s_dot[0][w]; sc1+=s_dot[1][w]; sc2+=s_dot[2][w]; sc3+=s_dot[3][w];
    $|    }
    $|    sc0*=0.044194173824f; sc1*=0.044194173824f; sc2*=0.044194173824f; sc3*=0.044194173824f;
    $|    auto upd=[&](float sc,float& m,float& l,float& z0,float& z1){
    $|      float mn=fmaxf(m,sc);
    $|      float al=(m==-INFINITY)?0.f:expf(m-mn);
    $|      float p=expf(sc-mn);
    $|      z0=fmaf(p,k0,z0*al); z1=fmaf(p,k1,z1*al);
    $|      l=l*al+p; m=mn;
    $|    };
    $|    upd(sc0,m0,l0,a00,a01); upd(sc1,m1,l1,a10,a11);
    $|    upd(sc2,m2,l2,a20,a21); upd(sc3,m3,l3,a30,a31);
    $|    __syncthreads();
    $|  }
    $|  auto store=[&](int a,float m,float l,float z0,float z1){
    $|    float* dst=split_buf+((long long)(row*num_splits+sp)*32+(hblk*4+a))*514;
    $|    if(!tid){dst[0]=m;dst[1]=l;}
    $|    dst[2+tid]=z0; dst[2+tid+256]=z1;
    $|  };
    $|  store(0,m0,l0,a00,a01); store(1,m1,l1,a10,a11);
    $|  store(2,m2,l2,a20,a21); store(3,m3,l3,a30,a31);
    $|}
    $|// Merge S KV splits + sink logit + inverse RoPE (grid_x=8, grid_y=rows, block_x=256).
    $|OP attend_decode_splitkv_merge(
    $|    const int* t,const float* sink,const float* split_buf,B* out){
    $|  if(blockIdx.z)return;
    $|  const int row=blockIdx.y, hblk=blockIdx.x, tid=threadIdx.x, lane=tid&31;
    $|  const int num_splits=gridDim.z;
    $|  const int* tr=t+row*4;
    $|  const int h0=4*hblk+32*((tr[0]>>20)-1), pos=tr[1], ratio=tr[2];
    $|  B* y=out+(long long)row*32768+h0*512;
    $|  #pragma unroll
    $|  for(int a=0;a<4;a++){
    $|    float m=sink[h0+a];
    $|    for(int sp=0;sp<num_splits;sp++){
    $|      const float* src=split_buf+((long long)(row*num_splits+sp)*32+(hblk*4+a))*514;
    $|      m=fmaxf(m,src[0]);
    $|    }
    $|    float l=expf(sink[h0+a]-m), z0=0.f, z1=0.f;
    $|    for(int sp=0;sp<num_splits;sp++){
    $|      const float* src=split_buf+((long long)(row*num_splits+sp)*32+(hblk*4+a))*514;
    $|      float ms=src[0], ls=src[1];
    $|      if(ls>0.f){
    $|        float w=expf(ms-m);
    $|        l+=ls*w;
    $|        z0=fmaf(w,src[2+tid],z0);
    $|        z1=fmaf(w,src[2+tid+256],z1);
    $|      }
    $|    }
    $|    float inv=1.f/l;
    $|    y[a*512+tid]=B(z0*inv);
    $|    y[a*512+tid+256]=B(z1*inv);
    $|  }
    $|  __syncthreads();
    $|  if(tid<128)rotate_pair(y+512*(tid>>5),lane,-pos,ratio>0);
    $|}
    $|// Opt-in FP8 (E4M3) KV cache store & 1-pass reader (halves KV memory bandwidth).
    $|#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    $|__device__ __forceinline__ unsigned char f32_to_e4m3(float v){
    $|  unsigned short h=__half_as_ushort(__float2half_rn(v));
    $|  unsigned pair=unsigned(h);
    $|  unsigned short e4;
    $|  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;":"=h"(e4):"r"(pair));
    $|  return (unsigned char)(e4&0xff);
    $|}
    $|__device__ __forceinline__ float e4m3_to_f32(unsigned char q){
    $|  unsigned f16x2;
    $|  asm("cvt.rn.f16x2.e4m3x2 %0, %1;":"=r"(f16x2):"h"((unsigned short)q));
    $|  return __half2float(__ushort_as_half((unsigned short)(f16x2&0xffffu)));
    $|}
    $|__device__ __forceinline__ unsigned e4m3x2_to_bf16x2(unsigned short q2,float sc){
    $|  unsigned f16x2;
    $|  asm("cvt.rn.f16x2.e4m3x2 %0, %1;":"=r"(f16x2):"h"(q2));
    $|  __half2 h=*reinterpret_cast<const __half2*>(&f16x2);
    $|  float2 f=__half22float2(h);
    $|  __nv_bfloat162 b2=make_bfloat162(B(f.x*sc),B(f.y*sc));
    $|  return *reinterpret_cast<const unsigned*>(&b2);
    $|}
    $|#else
    $|__device__ __forceinline__ unsigned char f32_to_e4m3(float v){
    $|  float c=fminf(448.f,fmaxf(-448.f,v));
    $|  return (unsigned char)(int(rintf(c*(127.f/448.f)))+128);
    $|}
    $|__device__ __forceinline__ float e4m3_to_f32(unsigned char q){
    $|  return (float(int(q)-128))*(448.f/127.f);
    $|}
    $|__device__ __forceinline__ unsigned e4m3x2_to_bf16x2(unsigned short q2,float sc){
    $|  __nv_bfloat162 b2=make_bfloat162(B(e4m3_to_f32(q2&255u)*sc),B(e4m3_to_f32(q2>>8)*sc));
    $|  return *reinterpret_cast<const unsigned*>(&b2);
    $|}
    $|#endif
    $|OP save_kv_fp8(const int* t,const B* kv_bf16,unsigned char* kv_u8,float* kv_scale){
    $|  t+=blockIdx.y*4;
    $|  int pos=t[1], ratio=t[2];
    $|  int row=gridDim.x==2?(pos/ratio):(pos&1023);
    $|  const B* src=kv_bf16+(long long)row*512;
    $|  float amax=1.e-6f;
    $|  FOR(i,512)amax=fmaxf(amax,fabsf(float(src[i])));
    $|  for(int d=16;d;d>>=1)amax=fmaxf(amax,__shfl_xor_sync(0xffffffff,amax,d));
    $|  __shared__ float sm[8];
    $|  if(!(threadIdx.x&31))sm[threadIdx.x>>5]=amax;
    $|  __syncthreads();
    $|  amax=sm[threadIdx.x&7];
    $|  for(int d=4;d;d>>=1)amax=fmaxf(amax,__shfl_xor_sync(0xffffffff,amax,d));
    $|  float sc=amax/448.f, inv=448.f/amax;
    $|  if(!threadIdx.x)kv_scale[row]=sc;
    $|  unsigned char* dst=kv_u8+(long long)row*512;
    $|  FOR(i,512)dst[i]=f32_to_e4m3(float(src[i])*inv);
    $|  pdl_trigger();
    $|}
    $|OP index_key_fp8(const int* t,const B* k_bf16,unsigned char* k_u8,float* k_scale){
    $|  t+=blockIdx.y*4;
    $|  int pos=t[1], ratio=t[2];
    $|  if(ratio==2 && !(pos&1))return;
    $|  int row=pos/ratio;
    $|  const B* src=k_bf16+(long long)row*128;
    $|  int i=threadIdx.x;
    $|  if(i>=128)return;
    $|  float v=float(src[i]), amax=fabsf(v);
    $|  for(int d=16;d;d>>=1)amax=fmaxf(amax,__shfl_xor_sync(0xffffffff,amax,d));
    $|  __shared__ float sm[4];
    $|  if(!(i&31))sm[i>>5]=amax;
    $|  __syncthreads();
    $|  amax=fmaxf(fmaxf(sm[0],sm[1]),fmaxf(sm[2],sm[3]));
    $|  amax=fmaxf(amax,1.e-6f);
    $|  if(!i)k_scale[row]=amax/448.f;
    $|  k_u8[(long long)row*128+i]=f32_to_e4m3(v*(448.f/amax));
    $|  pdl_trigger();
    $|}
    $|// Hybrid 448-FP8 (per-64 scale) + 64-BF16 RoPE KV row (608 bytes = 38*16B, matching TensorFold).
    $|// Bytes 0..447: 7 blocks of 64 E4M3; 448..575: 64 exact BF16 RoPE dims; 576..603: 7 float scales.
    $|__device__ __forceinline__ void quantize_hybrid_kv_row(const B* src,unsigned char* dst){
    $|  int warp=threadIdx.x>>5, lane=threadIdx.x&31;
    $|  if(warp<7){
    $|    int c0=warp*64+lane, c1=c0+32;
    $|    float v0=float(__ldg(src+c0)), v1=float(__ldg(src+c1));
    $|    float amax=fmaxf(fabsf(v0),fabsf(v1));
    $|    #pragma unroll
    $|    for(int d=16;d;d>>=1)amax=fmaxf(amax,__shfl_xor_sync(0xffffffff,amax,d));
    $|    amax=fmaxf(amax,1.e-6f);
    $|    float sc=amax*(1.f/448.f), inv=448.f/amax;
    $|    dst[c0]=f32_to_e4m3(v0*inv);
    $|    dst[c1]=f32_to_e4m3(v1*inv);
    $|    if(!lane)reinterpret_cast<float*>(dst+576)[warp]=sc;
    $|  }else{
    $|    reinterpret_cast<unsigned*>(dst+448)[lane]=__ldg(reinterpret_cast<const unsigned*>(src+448)+lane);
    $|  }
    $|}
    $|OP save_kv_fp8_row(const int* t,const B* kv_bf16,unsigned char* kv_fp8){
    $|  t+=blockIdx.y*4;
    $|  int pos=t[1], ratio=t[2];
    $|  bool pooled=gridDim.x==2;
    $|  if(blockIdx.x || (pooled && ratio==2 && !(pos&1)))return;
    $|  int row=pooled?(pos/ratio):(pos&1023);
    $|  quantize_hybrid_kv_row(kv_bf16+(long long)row*512,kv_fp8+(long long)row*608);
    $|}
    $|OP window_end_fp8(const int* t,const B* ring_bf16,unsigned char* ring_fp8){
    $|  int j=t[3]-1024+blockIdx.y;
    $|  if(j<0)return;
    $|  int row=(t[1]+j)&1023;
    $|  quantize_hybrid_kv_row(ring_bf16+(long long)row*512,ring_fp8+(long long)row*608);
    $|}
    $|// Single-launch Tensor Core 16-head Split-KV FP8 E4M3 decode FlashAttention
    $|// (528 B/row vs 1024 B/row BF16 -> 1.94x less KV HBM traffic, grid=2 x rows x 4, block=128).
    $|OP attend_tc16_fused_fp8(
    $|    const int* t,const B* q,const unsigned char* window_fp8,const unsigned char* pooled_fp8,
    $|    const float* sink,const int* sel,float* buf,unsigned* tickets,B* out){
    $|  t+=blockIdx.y*4;sel+=blockIdx.y*512;
    $|  const int h_local=16*blockIdx.x;
    $|  const int h0=32*((t[0]>>20)-1)+h_local;
    $|  const int pos=t[1],ratio=t[2];
    $|  const int tid=threadIdx.x,warp=tid>>5,lane=tid&31;
    $|  const int gid=lane>>2,tig=lane&3;
    $|  const int nw=min(pos+1,128),nc=ratio?(pos+1)/ratio:0,total=nw+min(nc,512);
    $|  const int split=blockIdx.z;
    $|  const int chunk=(total+3)>>2;
    $|  const int k_begin=split*chunk;
    $|  const int k_end=min(total,k_begin+chunk);
    $|  const int n=max(0,k_end-k_begin);
    $|  float* base=buf+(long long)((blockIdx.y*4+split)*32+h_local)*514;
    $|  __shared__ int offsets[160];
    $|  __shared__ union __align__(16) {
    $|    B q_s[16][512];
    $|    struct {
    $|      B kv_s[16][520];
    $|      float s_red[4][16][16];
    $|      B p_s[16][16];
    $|    } w;
    $|    float mult[16][4];
    $|  } smem;
    $|  __shared__ float row_m[16], row_l[16], row_alpha[16];
    $|  if(n==0){
    $|    if(tid<16){base[tid*514+512]=-INFINITY;base[tid*514+513]=0.f;}
    $|  }else{
    $|    const B* qrow=q+(long long)blockIdx.y*32768+h0*512;
    $|    for(int idx=tid;idx<16*64;idx+=128){
    $|      int hh=idx>>6, c8=idx&63;
    $|      reinterpret_cast<uint4*>(smem.q_s[hh])[c8]=__ldg(reinterpret_cast<const uint4*>(qrow+hh*512)+c8);
    $|    }
    $|    for(int i=tid;i<n;i+=128){
    $|      int j=k_begin+i;
    $|      int off=j<nw?((j+128*((pos-j)/128))&1023):(nc>512?sel[j-nw]:j-nw);
    $|      offsets[i]=off;
    $|    }
    $|    __syncthreads();
    $|    #pragma unroll
    $|    for(int hh=warp;hh<16;hh+=4)rotate_pair(smem.q_s[hh],lane,pos,ratio>0);
    $|    if(tid<16){row_m[tid]=-INFINITY;row_l[tid]=0.f;}
    $|    __syncthreads();
    $|    const int k_start=warp*128, o_col0=warp*128;
    $|    const B* qa0=smem.q_s[gid];
    $|    const B* qa1=smem.q_s[gid+8];
    $|    uint4 fragments[8];
    $|    #pragma unroll
    $|    for(int i=0;i<8;i++){
    $|      int c=k_start+i*16+2*tig;
    $|      fragments[i]=make_uint4(*reinterpret_cast<const unsigned*>(qa0+c),
    $|        *reinterpret_cast<const unsigned*>(qa1+c),*reinterpret_cast<const unsigned*>(qa0+c+8),
    $|        *reinterpret_cast<const unsigned*>(qa1+c+8));
    $|    }
    $|    __syncthreads();
    $|    float o[16][4]={};
    $|    for(int jb=0;jb<n;jb+=16){
    $|      int tile_n=min(16,n-jb);
    $|      // Load 16 hybrid rows = 16*(28 FP8 uint4 + 8 BF16 uint4) = 16*36 uint4 (paired e4m3x2 dequant).
    $|      for(int idx=tid;idx<16*36;idx+=128){
    $|        int kk=idx/36, c=idx-kk*36;
    $|        int i=jb+kk;
    $|        if(c<28){
    $|          uint4 out0=make_uint4(0u,0u,0u,0u), out1=make_uint4(0u,0u,0u,0u);
    $|          if(i<n){
    $|            int j=k_begin+i;
    $|            const unsigned char* src=(j<nw?window_fp8:pooled_fp8)+(long long)offsets[i]*608;
    $|            float sc=__ldg(reinterpret_cast<const float*>(src+576)+(c>>2));
    $|            uint4 raw=__ldg(reinterpret_cast<const uint4*>(src)+c);
    $|            out0.x=e4m3x2_to_bf16x2(raw.x&0xffffu,sc);
    $|            out0.y=e4m3x2_to_bf16x2(raw.x>>16,sc);
    $|            out0.z=e4m3x2_to_bf16x2(raw.y&0xffffu,sc);
    $|            out0.w=e4m3x2_to_bf16x2(raw.y>>16,sc);
    $|            out1.x=e4m3x2_to_bf16x2(raw.z&0xffffu,sc);
    $|            out1.y=e4m3x2_to_bf16x2(raw.z>>16,sc);
    $|            out1.z=e4m3x2_to_bf16x2(raw.w&0xffffu,sc);
    $|            out1.w=e4m3x2_to_bf16x2(raw.w>>16,sc);
    $|          }
    $|          reinterpret_cast<uint4*>(smem.w.kv_s[kk])[c*2]=out0;
    $|          reinterpret_cast<uint4*>(smem.w.kv_s[kk])[c*2+1]=out1;
    $|        }else{
    $|          uint4 v=make_uint4(0u,0u,0u,0u);
    $|          if(i<n){
    $|            int j=k_begin+i;
    $|            const unsigned char* src=(j<nw?window_fp8:pooled_fp8)+(long long)offsets[i]*608;
    $|            v=__ldg(reinterpret_cast<const uint4*>(src+448)+(c-28));
    $|          }
    $|          reinterpret_cast<uint4*>(smem.w.kv_s[kk])[56+(c-28)]=v;
    $|        }
    $|      }
    $|      __syncthreads();
    $|      float d00=0.f,d01=0.f,d02=0.f,d03=0.f;
    $|      float d10=0.f,d11=0.f,d12=0.f,d13=0.f;
    $|      #pragma unroll
    $|      for(int kk=0;kk<128;kk+=16){
    $|        int kc=k_start+kk;
    $|        uint4 f=fragments[kk/16];
    $|        unsigned b00,b01,b10,b11;
    $|        unsigned addr=__cvta_generic_to_shared(&smem.w.kv_s[(lane&7)+(lane>>4)*8][kc+8*((lane>>3)&1)]);
    $|        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
    $|          :"=r"(b00),"=r"(b01),"=r"(b10),"=r"(b11):"r"(addr):"memory");
    $|        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
    $|          :"+f"(d00),"+f"(d01),"+f"(d02),"+f"(d03):"r"(f.x),"r"(f.y),"r"(f.z),"r"(f.w),"r"(b00),"r"(b01));
    $|        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
    $|          :"+f"(d10),"+f"(d11),"+f"(d12),"+f"(d13):"r"(f.x),"r"(f.y),"r"(f.z),"r"(f.w),"r"(b10),"r"(b11));
    $|      }
    $|      smem.w.s_red[warp][gid][2*tig]=d00;
    $|      smem.w.s_red[warp][gid][2*tig+1]=d01;
    $|      smem.w.s_red[warp][gid+8][2*tig]=d02;
    $|      smem.w.s_red[warp][gid+8][2*tig+1]=d03;
    $|      smem.w.s_red[warp][gid][8+2*tig]=d10;
    $|      smem.w.s_red[warp][gid][8+2*tig+1]=d11;
    $|      smem.w.s_red[warp][gid+8][8+2*tig]=d12;
    $|      smem.w.s_red[warp][gid+8][8+2*tig+1]=d13;
    $|      __syncthreads();
    $|      int sh0=tid>>4, sj=tid&15;
    $|      #pragma unroll
    $|      for(int hp=0;hp<2;hp++){
    $|        int sh=hp*8+sh0;
    $|        float sc=-INFINITY;
    $|        if(sj<tile_n){
    $|          sc=(smem.w.s_red[0][sh][sj]+smem.w.s_red[1][sh][sj]+smem.w.s_red[2][sh][sj]+smem.w.s_red[3][sh][sj])*0.044194173824f;
    $|        }
    $|        float mx=sc;
    $|        #pragma unroll
    $|        for(int off=8;off;off>>=1)mx=fmaxf(mx,__shfl_xor_sync(0xffffffff,mx,off));
    $|        float m_old=row_m[sh];
    $|        float m_new=fmaxf(m_old,mx);
    $|        float alpha=(m_old==-INFINITY)?0.f:expf(m_old-m_new);
    $|        float pv=sj<tile_n?expf(sc-m_new):0.f;
    $|        smem.w.p_s[sh][sj]=B(pv);
    $|        float ls=pv;
    $|        #pragma unroll
    $|        for(int off=8;off;off>>=1)ls+=__shfl_xor_sync(0xffffffff,ls,off);
    $|        if(!sj){
    $|          row_m[sh]=m_new;
    $|          row_l[sh]=row_l[sh]*alpha+ls;
    $|          row_alpha[sh]=alpha;
    $|        }
    $|      }
    $|      __syncthreads();
    $|      float a_lo=row_alpha[gid], a_hi=row_alpha[gid+8];
    $|      unsigned pa0=*reinterpret_cast<const unsigned*>(&smem.w.p_s[gid][2*tig]);
    $|      unsigned pa1=*reinterpret_cast<const unsigned*>(&smem.w.p_s[gid+8][2*tig]);
    $|      unsigned pa2=*reinterpret_cast<const unsigned*>(&smem.w.p_s[gid][2*tig+8]);
    $|      unsigned pa3=*reinterpret_cast<const unsigned*>(&smem.w.p_s[gid+8][2*tig+8]);
    $|      #pragma unroll
    $|      for(int nt=0;nt<16;nt++){
    $|        o[nt][0]*=a_lo; o[nt][1]*=a_lo; o[nt][2]*=a_hi; o[nt][3]*=a_hi;
    $|        unsigned vb0,vb1;
    $|        unsigned addr=__cvta_generic_to_shared(&smem.w.kv_s[lane&15][o_col0+nt*8]);
    $|        asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
    $|          :"=r"(vb0),"=r"(vb1):"r"(addr):"memory");
    $|        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
    $|          :"+f"(o[nt][0]),"+f"(o[nt][1]),"+f"(o[nt][2]),"+f"(o[nt][3]):"r"(pa0),"r"(pa1),"r"(pa2),"r"(pa3),"r"(vb0),"r"(vb1));
    $|      }
    $|      __syncthreads();
    $|    }
    $|    #pragma unroll
    $|    for(int nt=0;nt<16;nt++){
    $|      int c0=o_col0+nt*8+2*tig;
    $|      base[gid*514+c0]=o[nt][0];
    $|      base[gid*514+c0+1]=o[nt][1];
    $|      base[(gid+8)*514+c0]=o[nt][2];
    $|      base[(gid+8)*514+c0+1]=o[nt][3];
    $|    }
    $|    if(tid<16){
    $|      base[tid*514+512]=row_m[tid];
    $|      base[tid*514+513]=row_l[tid];
    $|    }
    $|  }
    $|  __threadfence();
    $|  __syncthreads();
    $|  __shared__ int last;
    $|  if(tid==0)last=atomicInc(tickets+blockIdx.y*2+blockIdx.x,3)==3;
    $|  __syncthreads();
    $|  if(!last)return;
    $|  __threadfence();
    $|  if(tid<16){
    $|    int h=h_local+tid;
    $|    float m=sink[h0+tid];
    $|    float ms[4],ls[4];
    $|    #pragma unroll
    $|    for(int s=0;s<4;s++){
    $|      const float* p=buf+(long long)((blockIdx.y*4+s)*32+h)*514;
    $|      ms[s]=ld_cg(p+512); ls[s]=ld_cg(p+513);
    $|      m=fmaxf(m,ms[s]);
    $|    }
    $|    float sum=expf(sink[h0+tid]-m);
    $|    #pragma unroll
    $|    for(int s=0;s<4;s++){
    $|      float f=(ls[s]>0.f)?expf(ms[s]-m):0.f;
    $|      sum+=f*ls[s];
    $|      smem.mult[tid][s]=f;
    $|    }
    $|    float inv=1.f/sum;
    $|    #pragma unroll
    $|    for(int s=0;s<4;s++)smem.mult[tid][s]*=inv;
    $|  }
    $|  __syncthreads();
    $|  B* y=out+(long long)blockIdx.y*32768+h0*512;
    $|  #pragma unroll
    $|  for(int a=0;a<16;a++){
    $|    int h=h_local+a;
    $|    float z0=0.f,z1=0.f,z2=0.f,z3=0.f;
    $|    #pragma unroll
    $|    for(int s=0;s<4;s++){
    $|      float w=smem.mult[a][s];
    $|      if(w>0.f){
    $|        const float* p=buf+(long long)((blockIdx.y*4+s)*32+h)*514;
    $|        z0=fmaf(w,ld_cg(p+tid),z0);
    $|        z1=fmaf(w,ld_cg(p+tid+128),z1);
    $|        z2=fmaf(w,ld_cg(p+tid+256),z2);
    $|        z3=fmaf(w,ld_cg(p+tid+384),z3);
    $|      }
    $|    }
    $|    y[a*512+tid]=B(z0);
    $|    y[a*512+tid+128]=B(z1);
    $|    y[a*512+tid+256]=B(z2);
    $|    y[a*512+tid+384]=B(z3);
    $|  }
    $|  __syncthreads();
    $|  #pragma unroll
    $|  for(int hh=warp;hh<16;hh+=4)rotate_pair(y+hh*512,lane,-pos,ratio>0);
    $|}
  code
}
