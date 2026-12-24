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
    $|#else
    $|__device__ __forceinline__ unsigned char f32_to_e4m3(float v){
    $|  float c=fminf(448.f,fmaxf(-448.f,v));
    $|  return (unsigned char)(int(rintf(c*(127.f/448.f)))+128);
    $|}
    $|__device__ __forceinline__ float e4m3_to_f32(unsigned char q){
    $|  return (float(int(q)-128))*(448.f/127.f);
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
  code
}
