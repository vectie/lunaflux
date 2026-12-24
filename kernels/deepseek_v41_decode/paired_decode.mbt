///|
/// Six-row TP2 target kernels and the verified draft shortlist.
fn paired_decode() -> String {
  let code =
    $|// Read-only lookahead on a second capture stream. One lane issues
    $|// bulk L2 reads, with the two blocks striped to cap in-flight traffic.
    $|__device__ __forceinline__ void decode_touch(const char* ptr, int bytes){
    $|  if((reinterpret_cast<unsigned long long>(ptr) & 15) || bytes<=0 || (bytes&15))return;
    $|#if __CUDA_ARCH__ >= 900
    $|  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;"::"l"(ptr),"r"(bytes):"memory");
    $|#endif
    $|}
    $|__device__ __forceinline__ void discard_l2_128(const void* ptr){
    $|#if __CUDA_ARCH__ >= 800
    $|  asm volatile("discard.global.L2 [%0], 128;"::"l"(ptr):"memory");
    $|#endif
    $|}
    $|__device__ __forceinline__ unsigned long long decode_time(){
    $|  unsigned long long stamp;
    $|  asm volatile("mov.u64 %0, %%globaltimer;":"=l"(stamp));
    $|  return stamp;
    $|}
    $|OP lf_prefetch_x(const char* b,const Matrix* qa,const Matrix* kv,const Matrix* qb,
    $|            const Pair* p,const char* ready){
    $|  if(threadIdx.x || qa[0].bits!=10 || kv[0].bits!=10 || qb[0].bits!=10)return;
    $|  // 350 x 16 KiB of QA/KV and the first 32 of 80 K stripes of Q-B.
    $|  unsigned long long at=decode_time();
    $|  for(int j=blockIdx.x;j<670;j+=gridDim.x){
    $|    const char* src=nullptr;
    $|    if(j<250)src=b+qa[0].tr+j*16384;
    $|    else if(j<350)src=b+kv[0].tr+(j-250)*16384;
    $|    else {
    $|      int i=j-350;
    $|      src=gridDim.x==3 ? ready+i*16384 :
    $|        b+qb[0].tr+(i/10)*327680+int(p->rank)*163840+(i%10)*16384;
    $|    }
    $|    decode_touch(src,16384);
    $|    at+=112*gridDim.x;
    $|    while(decode_time()<at){}
    $|  }
    $|}
    $|OP lf_prefetch_o(const char* b,const Matrix* a,const Matrix* ob,const Pair* p){
    $|  if(threadIdx.x)return;
    $|  int rank=int(p->rank);
    $|  for(int j=blockIdx.x;j<768;j+=gridDim.x){
    $|    if(j<640){
    $|      Matrix ma=a[rank*4+j/160];
    $|      if(ma.bits==10)decode_touch(b+ma.tr+(j%160)*16384,16384);
    $|    }else if(ob[0].bits==10){
    $|      decode_touch(b+ob[0].tr+rank*13107200+(j-640)*16384,16384);
    $|    }
    $|  }
    $|}
    $|// Split side-stream F prefetch (zero contention with wo_b and router):
    $|// 1. lf_prefetch_f_gate runs during wo_b's RoCE exchange_scatter (240 x 16 KiB = 3.75 MiB).
    $|// 2. lf_prefetch_f_sh runs after f16mv_router_96 during select6_jobs + transform_h
    $|//    (256 x 16 KiB = 4 MiB, first 8 x 16 KiB of all 16 K-slices of shared expert 384 w1/w3).
    $|OP lf_prefetch_f_gate(const char* gate_w){
    $|  if(threadIdx.x)return;
    $|  unsigned long long at=decode_time();
    $|  for(int j=blockIdx.x;j<240;j+=gridDim.x){
    $|    decode_touch(gate_w+(long long)j*16384,16384);
    $|    at+=112*gridDim.x;
    $|    while(decode_time()<at){}
    $|  }
    $|}
    $|OP lf_prefetch_f_sh(const char* b,const Matrix* m){
    $|  if(threadIdx.x)return;
    $|  Matrix w1=m[3*384+0], w3=m[3*384+1];
    $|  if(w1.bits!=10 || w3.bits!=10)return;
    $|  unsigned long long at=decode_time();
    $|  for(int i=blockIdx.x;i<256;i+=gridDim.x){
    $|    int chunk=i>>5, branch=(i>>4)&1, part=i&15;
    $|    long long tr=branch?w3.tr:w1.tr;
    $|    decode_touch(b+tr+(long long)part*230400+(long long)chunk*16384,16384);
    $|    at+=112*gridDim.x;
    $|    while(decode_time()<at){}
    $|  }
    $|}
    $|
    $|// Eight 40-bit lane slices occupy ten 32-bit words. The last 11 bits
    $|// of the preceding lane complete each packet, including the wrap at lane 0.
    $|OP pack_qb_lanes(const char* b,const Matrix* m,const Pair* p,unsigned* packed){
    $|  int w=threadIdx.x/32,l=threadIdx.x%32, x=blockIdx.x, group=blockIdx.y;
    $|  const unsigned* src=(const unsigned*)(b+m[0].tr);
    $|  unsigned top[8], tails[2]={};
    $|  #pragma unroll
    $|  for(int j=0;j<8;j++){
    $|    int tile=int(p->rank)*1024+8*x+2*w+(j&1);
    $|    const unsigned* q=src+((group*4+j/2)*2048+tile)*40+(l*40)/32;
    $|    int s=(l*40)&31;
    $|    top[j]=__funnelshift_l(q[1],q[0],s);
    $|    unsigned tail=(q[1]>>(24-s))&255u;
    $|    tails[j/4]|=tail<<(8*(j%4));
    $|  }
    $|  unsigned* out=packed+((x*4+w)*20+group)*320;
    $|  ((uint4*)out)[l]=make_uint4(top[0],top[1],top[2],top[3]);
    $|  ((uint4*)out)[32+l]=make_uint4(top[4],top[5],top[6],top[7]);
    $|  ((uint2*)(out+256))[l]=make_uint2(tails[0],tails[1]);
    $|}
    $|struct QuerySlice {uint4 lo,hi;uint2 end;};
    $|__device__ __forceinline__ QuerySlice decode_load(const unsigned* s,int l){
    $|  return {__ldg((const uint4*)s+l),__ldg((const uint4*)s+32+l),__ldg((const uint2*)(s+256)+l)};
    $|}
    $|__device__ __forceinline__ void decode_frag(unsigned hi, unsigned tail, unsigned prev,unsigned (&v)[4]){
    $|  unsigned a=(prev<<21)|(hi>>11);
    $|  unsigned b=(hi<<21)|(tail<<13);
    $|  unsigned code[8];
    $|  #pragma unroll
    $|  for(int j=0;j<8;j++){
    $|    unsigned shift=j*5;
    $|    unsigned bits=shift<32?__funnelshift_l(b,a,shift):b<<(shift-32);
    $|    code[j]=__dp4a((bits>>16)*0x83DCD12Du,0x01010101u,0x6400u);
    $|  }
    $|  const unsigned scale=__half_as_ushort(__float2half_rn(0.00676727294921875f))*0x10001u;
    $|  const unsigned bias=__half_as_ushort(__float2half_rn(-10.3828125f))*0x10001u;
    $|  #pragma unroll
    $|  for(int i=0;i<4;i++){
    $|    unsigned pair=__byte_perm(code[2*i],code[2*i+1],0x5410);
    $|    asm("fma.rn.f16x2 %0,%1,%2,%3;":"=r"(v[i]):"r"(pair),"r"(scale),"r"(bias));
    $|  }
    $|}
    $|__device__ __forceinline__ void decode_mma(float (&v)[4],unsigned (&f)[4],unsigned x,unsigned y){
    $|  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
    $|    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
    $|    :"+f"(v[0]),"+f"(v[1]),"+f"(v[2]),"+f"(v[3])
    $|    :"r"(f[0]),"r"(f[2]),"r"(f[1]),"r"(f[3]),"r"(x),"r"(y));
    $|}
    $|OP mat_decode_qb(const char* b,const Matrix* m,const __half* hx,B* dst,const Pair* p,const unsigned* packed){
    $|  int w=threadIdx.x/32,l=threadIdx.x%32,g=l>>2,t=l&3;
    $|  __shared__ float red[6][128];
    $|  const unsigned* base=packed+(blockIdx.x*4+w)*20*320;
    $|  const __half* x=hx+min(g,5)*1280+2*t;
    $|  float v[2][4]={};
    $|  QuerySlice cur=decode_load(base,l);
    $|  #pragma unroll 1
    $|  for(int group=0;group<20;group++){
    $|    QuerySlice nx;
    $|    if(group<19)nx=decode_load(base+(group+1)*320,l);
    $|    unsigned data[8]={cur.lo.x,cur.lo.y,cur.lo.z,cur.lo.w,cur.hi.x,cur.hi.y,cur.hi.z,cur.hi.w};
    $|    #pragma unroll
    $|    for(int k=0;k<4;k++){
    $|      unsigned first=data[2*k],second=data[2*k+1];
    $|      unsigned tails=(k<2?cur.end.x:cur.end.y)>>(16*(k%2));
    $|      unsigned lo=tails&255u,hi=(tails>>8)&255u;
    $|      unsigned prev=__shfl_sync(0xffffffffu,((first&7u)<<8)|lo|(((second&7u)<<8|hi)<<16),(l+31)&31);
    $|      unsigned f[4],h[4];
    $|      decode_frag(first,lo,prev&2047u,f);
    $|      decode_frag(second,hi,prev>>16,h);
    $|      int i=64*group+k*16;
    $|      unsigned a=__ldg((const unsigned*)(x+i)), c=__ldg((const unsigned*)(x+i+8));
    $|      decode_mma(v[0],f,a,c);decode_mma(v[1],h,a,c);
    $|    }
    $|    if(group<19)cur=nx;
    $|  }
    $|  #pragma unroll
    $|  for(int j=0;j<2;j++)if(t<3){
    $|    int c=w*32+j*16+g;
    $|    red[2*t][c]=v[j][0];red[2*t][c+8]=v[j][2];
    $|    red[2*t+1][c]=v[j][1];red[2*t+1][c+8]=v[j][3];
    $|  }
    $|  __syncthreads();
    $|  int col=int(p->rank)*16384+blockIdx.x*128;
    $|  for(int r=w;r<6;r+=4)
    $|    store_wht128(red[r],(const __half*)(b+m[0].sv)+col,dst+r*32768+col);
    $|}
    $|
    $|// 16 warps keep the original 16 partial values in shared memory. Fold in
    $|// original order. The only global temporary is the already-reduced row.
    $|template<int N>
    $|__device__ __forceinline__ void reduce_decode(const char* b,const Matrix* m,const __half* hx,float* out,const Pair* p){
    $|  constexpr int K=(N==5120?4096:5120), steps=K/256, width=N==5120?8192:5120;
    $|  const int warp=threadIdx.x/32,l=threadIdx.x%32,g=l/4,t=l%4;
    $|  const int start=(N==5120?int(p->rank)*4096:0)+warp*(K/16);
    $|  const unsigned* src=(const unsigned*)(b+m[0].tr)+((start>>4)*(N/16)+blockIdx.x*2)*40;
    $|  const __half* x=hx+min(g,5)*width+start+2*t;
    $|  __shared__ __align__(16) unsigned tile[16][3][80];
    $|  __shared__ float partial[16][6][32];
    $|  float v[2][4]={};
    $|  auto send=[&](int j){
    $|    if(j<steps && l<20){
    $|      unsigned sm=__cvta_generic_to_shared(tile[warp][j%3]+4*l);
    $|      asm volatile("cp.async.cg.shared.global [%0],[%1],16;"::"r"(sm),"l"(src+j*(N/16)*40+l*4):"memory");
    $|    }
    $|    asm volatile("cp.async.commit_group;":::"memory");
    $|  };
    $|  send(0);send(1);
    $|  #pragma unroll 1
    $|  for(int j=0;j<steps;j++){
    $|    send(j+2);
    $|    asm volatile("cp.async.wait_group 2;":::"memory");
    $|    __syncwarp();
    $|    const unsigned* a=tile[warp][j%3];
    $|    Packet<10> q(a,l),s(a+40,l);
    $|    __syncwarp();
    $|    unsigned f[4],h[4];
    $|    q.fragments(f);s.fragments(h);
    $|    unsigned u=__ldg((const unsigned*)(x+j*16)),z=__ldg((const unsigned*)(x+j*16+8));
    $|    decode_mma(v[0],f,u,z);decode_mma(v[1],h,u,z);
    $|  }
    $|  asm volatile("cp.async.wait_group 0;":::"memory");
    $|  #pragma unroll
    $|  for(int j=0;j<2;j++)if(t<3){
    $|    int c=j*16+g;
    $|    partial[warp][2*t][c]=v[j][0];partial[warp][2*t][8+c]=v[j][2];
    $|    partial[warp][2*t+1][c]=v[j][1];partial[warp][2*t+1][8+c]=v[j][3];
    $|  }
    $|  __syncthreads();
    $|  if(warp<6){
    $|    float s=partial[0][warp][l];
    $|    #pragma unroll
    $|    for(int j=1;j<16;j++)s+=partial[j][warp][l];
    $|    int idx=warp*N+blockIdx.x*32+l;
    $|    out[idx]=s;
    $|    if constexpr(N==5120)reinterpret_cast<float*>(p->tx)[idx]=s;
    $|  }
    $|}
    $|#define ABC_REDUCE(N) OP reduce_decode_##N(const char* b,const Matrix* m,const __half* hx,float* out,const Pair* p){reduce_decode<N>(b,m,hx,out,p);}
    $|ABC_REDUCE(1280)
    $|ABC_REDUCE(512)
    $|ABC_REDUCE(5120)
    $|OP mat_decode_finish(const char* b,const Matrix* m,const float* tmp,B* out){
    $|  __shared__ float scratch[128];
    $|  int c=blockIdx.x*128+threadIdx.x,i=blockIdx.y*gridDim.x*128+c;
    $|  float v=wht(tmp[i],scratch);
    $|  out[i]=B(v*(1.f/128.f)*float(((const __half*)(b+m[0].sv))[c]));
    $|}
    $|// Fused wq_a + wkv input transform (grid_x=40, grid_y=6, grid_z=2, block_x=128).
    $|// Reads `in` once from L2; z=0 writes hx[0..5] for wq_a, z=1 writes hx[6..11] for wkv.
    $|OP transform_h_qakv(const char* b,const Matrix* m_qa,const Matrix* m_kv,const B* x,__half* hx){
    $|  __shared__ float tmp[128];
    $|  int i=blockIdx.x*128+threadIdx.x, r=blockIdx.y, z=blockIdx.z;
    $|  const Matrix& d=z?m_kv[0]:m_qa[0];
    $|  float v=float(__ldg(x+(long long)r*H+i))*float(__ldg(reinterpret_cast<const __half*>(b+d.su)+i));
    $|  hx[(long long)(z*6+r)*H+i]=__float2half_rn(wht(v,tmp));
    $|}
    $|// Fused wq_a (1280, blocks 0..39) + wkv (512, blocks 40..55) decode reduction (grid_x=56, block_x=512).
    $|// Single shared staging block (27.6 KB, matching reduce_decode_1280).
    $|OP reduce_decode_qakv(const char* b,const Matrix* m_qa,const Matrix* m_kv,const __half* hx,float* out){
    $|  const bool is_kv=blockIdx.x>=40;
    $|  const int N=is_kv?512:1280, bx=is_kv?(blockIdx.x-40):blockIdx.x;
    $|  const Matrix& mat=is_kv?m_kv[0]:m_qa[0];
    $|  const __half* hx_base=is_kv?(hx+6*H):hx;
    $|  float* dst=is_kv?(out+6*1280):out;
    $|  constexpr int K=5120, steps=K/256;
    $|  const int warp=threadIdx.x/32,l=threadIdx.x%32,g=l/4,t=l%4;
    $|  const int start=warp*(K/16);
    $|  const int nt=N>>4;
    $|  const unsigned* src=(const unsigned*)(b+mat.tr)+((start>>4)*nt+bx*2)*40;
    $|  const __half* x=hx_base+min(g,5)*5120+start+2*t;
    $|  __shared__ __align__(16) unsigned tile[16][3][80];
    $|  __shared__ float partial[16][6][32];
    $|  float v[2][4]={};
    $|  auto send=[&](int j){
    $|    if(j<steps && l<20){
    $|      unsigned sm=__cvta_generic_to_shared(tile[warp][j%3]+4*l);
    $|      asm volatile("cp.async.cg.shared.global [%0],[%1],16;"::"r"(sm),"l"(src+j*nt*40+l*4):"memory");
    $|    }
    $|    asm volatile("cp.async.commit_group;":::"memory");
    $|  };
    $|  send(0);send(1);
    $|  #pragma unroll 1
    $|  for(int j=0;j<steps;j++){
    $|    send(j+2);
    $|    asm volatile("cp.async.wait_group 2;":::"memory");
    $|    __syncwarp();
    $|    const unsigned* a=tile[warp][j%3];
    $|    Packet<10> q(a,l),s(a+40,l);
    $|    __syncwarp();
    $|    unsigned f[4],h[4];
    $|    q.fragments(f);s.fragments(h);
    $|    unsigned u=__ldg((const unsigned*)(x+j*16)),z=__ldg((const unsigned*)(x+j*16+8));
    $|    decode_mma(v[0],f,u,z);decode_mma(v[1],h,u,z);
    $|  }
    $|  asm volatile("cp.async.wait_group 0;":::"memory");
    $|  #pragma unroll
    $|  for(int j=0;j<2;j++)if(t<3){
    $|    int c=j*16+g;
    $|    partial[warp][2*t][c]=v[j][0];partial[warp][2*t][8+c]=v[j][2];
    $|    partial[warp][2*t+1][c]=v[j][1];partial[warp][2*t+1][8+c]=v[j][3];
    $|  }
    $|  __syncthreads();
    $|  if(warp<6){
    $|    float s=partial[0][warp][l];
    $|    #pragma unroll
    $|    for(int j=1;j<16;j++)s+=partial[j][warp][l];
    $|    dst[warp*N+bx*32+l]=s;
    $|  }
    $|}
    $|// Fused wq_a (blocks 0..9) + wkv (blocks 10..13) finish WHT + sv scale (grid_x=14, grid_y=6, block_x=128).
    $|OP mat_decode_finish_qakv(const char* b,const Matrix* m_qa,const Matrix* m_kv,const float* tmp,B* qa,B* kv){
    $|  __shared__ float scratch[128];
    $|  bool is_kv=blockIdx.x>=10;
    $|  int bx=is_kv?(blockIdx.x-10):blockIdx.x;
    $|  int n=is_kv?512:1280;
    $|  int c=bx*128+threadIdx.x;
    $|  const float* src=is_kv?(tmp+6*1280):tmp;
    $|  B* dst=is_kv?kv:qa;
    $|  const Matrix& d=is_kv?m_kv[0]:m_qa[0];
    $|  int idx=blockIdx.y*n+c;
    $|  float v=wht(src[idx],scratch);
    $|  dst[idx]=B(v*(1.f/128.f)*float(__ldg(reinterpret_cast<const __half*>(b+d.sv)+c)));
    $|}
    $|// In-shared-memory Split-K=16 for wo_a (k=4096, n=1024, 4 active slots/rank, 0 idle CTAs).
    $|OP reduce_decode_woa(const char* b,const Matrix* m,const __half* hx,float* out,const Pair* p){
    $|  constexpr int K=4096, N=1024, steps=K/256;
    $|  const int warp=threadIdx.x/32, l=threadIdx.x%32, g=l/4, t=l%4;
    $|  const int s=int(p->rank)*4+blockIdx.z;
    $|  const int start=warp*(K/16);
    $|  const unsigned* src=(const unsigned*)(b+m[s].tr)+((start>>4)*(N/16)+blockIdx.x*2)*40;
    $|  const __half* x=hx+((long long)min(g,5)*8+s)*K+start+2*t;
    $|  __shared__ __align__(16) unsigned tile[16][3][80];
    $|  __shared__ float partial[16][6][32];
    $|  float v[2][4]={};
    $|  auto send=[&](int j){
    $|    if(j<steps && l<20){
    $|      unsigned sm=__cvta_generic_to_shared(tile[warp][j%3]+4*l);
    $|      asm volatile("cp.async.cg.shared.global [%0],[%1],16;"::"r"(sm),"l"(src+j*(N/16)*40+l*4):"memory");
    $|    }
    $|    asm volatile("cp.async.commit_group;":::"memory");
    $|  };
    $|  send(0);send(1);
    $|  #pragma unroll 1
    $|  for(int j=0;j<steps;j++){
    $|    send(j+2);
    $|    asm volatile("cp.async.wait_group 2;":::"memory");
    $|    __syncwarp();
    $|    const unsigned* a=tile[warp][j%3];
    $|    Packet<10> q(a,l),r(a+40,l);
    $|    __syncwarp();
    $|    unsigned f[4],h[4];
    $|    q.fragments(f);r.fragments(h);
    $|    unsigned u=__ldg((const unsigned*)(x+j*16)),z=__ldg((const unsigned*)(x+j*16+8));
    $|    decode_mma(v[0],f,u,z);decode_mma(v[1],h,u,z);
    $|  }
    $|  asm volatile("cp.async.wait_group 0;":::"memory");
    $|  #pragma unroll
    $|  for(int j=0;j<2;j++)if(t<3){
    $|    int c=j*16+g;
    $|    partial[warp][2*t][c]=v[j][0];partial[warp][2*t][8+c]=v[j][2];
    $|    partial[warp][2*t+1][c]=v[j][1];partial[warp][2*t+1][8+c]=v[j][3];
    $|  }
    $|  __syncthreads();
    $|  if(warp<6){
    $|    float sum=partial[0][warp][l];
    $|    #pragma unroll
    $|    for(int j=1;j<16;j++)sum+=partial[j][warp][l];
    $|    out[((long long)warp*8+s)*N+blockIdx.x*32+l]=sum;
    $|  }
    $|}
    $|OP mat_decode_finish_woa(const char* b,const Matrix* m,const float* tmp,B* out,const Pair* p){
    $|  __shared__ float scratch[128];
    $|  const int s=int(p->rank)*4+blockIdx.z;
    $|  const int c=blockIdx.x*128+threadIdx.x;
    $|  const long long idx=((long long)blockIdx.y*8+s)*1024+c;
    $|  float v=wht(tmp[idx],scratch);
    $|  out[idx]=B(v*(1.f/128.f)*float(__ldg(reinterpret_cast<const __half*>(b+m[s].sv)+c)));
    $|}
    $|
    $|// one winner per 16 raw logits on tail rows. Preserve the first full
    $|// correction and cross-rank choice. Normalize over the corrected subset.
    $|// This is an approximate proposal. Its result must pass target verification.
    $|OP draft_nominate(B* logits,int* ids){
    $|  int row=blockIdx.y, j=blockIdx.x*256+threadIdx.x;
    $|  if(j>=64640)return;
    $|  B* base=logits+(row+1)*64640;
    $|  float val=float(base[j]);int best=j;
    $|  #pragma unroll
    $|  for(int d=8;d;d>>=1){
    $|    float z=__shfl_xor_sync(0xffffffff,val,d,16);
    $|    int i=__shfl_xor_sync(0xffffffff,best,d,16);
    $|    if(z>val||(z==val&&i<best)){val=z;best=i;}
    $|  }
    $|  if(!(j&15))ids[row*4040+j/16]=best;
    $|  if(j!=best)base[j]=B(-INFINITY);
    $|}
    $|template<int R> __device__ __forceinline__ void draft_correct(
    $|    const int* mtp,const B* w1,const __half* w2,B* logits,const int* ids){
    $|  int tok=mtp[R],n=blockIdx.x*64+threadIdx.x;
    $|  __shared__ float emb[256];
    $|  for(int j=threadIdx.x;j<256;j+=64)
    $|    emb[j]=(tok>=0&&tok<129280)?float(w1[tok*256+j]):0.f;
    $|  __syncthreads();
    $|  if(n>=4040)return;
    $|  const int v=ids[(R-1)*4040+n];
    $|  const auto ptr=(const uint4*)w2+(v/32)*1024+(v%32);
    $|  float sum=0.f;
    $|  #pragma unroll 8
    $|  for(int i=0;i<32;i++){
    $|    uint4 wb=__ldg(ptr+32*i);
    $|    const __half* wp=(const __half*)&wb;
    $|    #pragma unroll
    $|    for(int j=0;j<8;j++)sum=fmaf(emb[i*8+j],float(wp[j]),sum);
    $|  }
    $|  auto y=logits+R*64640+v;
    $|  *y=B(float(*y)+sum);
    $|}
    $|#define DRAFT_CORRECTION(R) OP draft_correct_##R(const int* mtp,const B* w1,const __half* w2,B* logits,const int* ids){draft_correct<R>(mtp,w1,w2,logits,ids);}
    $|DRAFT_CORRECTION(1)
    $|DRAFT_CORRECTION(2)
    $|DRAFT_CORRECTION(3)
    $|DRAFT_CORRECTION(4)
    $|// Shortlist-only argmax + softmax mass over 4040 nominated draft_ids (16x faster than 64640 scan).
    $|template<int R>
    $|__device__ __forceinline__ void draft_pick_impl(
    $|    const Pair* p,const B* head_out,const int* draft_ids,int* mtp_ids){
    $|  const B* x=head_out+(long long)R*64640;
    $|  const int* cand=draft_ids+(R-1)*4040;
    $|  const int off=int(p->rank)*64640;
    $|  const int i=threadIdx.x;
    $|  int id=0;
    $|  float best=-INFINITY;
    $|  for(int j=i;j<4040;j+=256){
    $|    int tok=cand[j];
    $|    float v=float(__ldg(x+tok));
    $|    if(v>best||(v==best&&tok<id)){best=v;id=tok;}
    $|  }
    $|  __shared__ float vals[8];__shared__ int idx[8];
    $|  for(int d=16;d;d>>=1){
    $|    float v=__shfl_xor_sync(0xffffffff,best,d);
    $|    int k=__shfl_xor_sync(0xffffffff,id,d);
    $|    if(v>best||(v==best&&k<id)){best=v;id=k;}
    $|  }
    $|  if(!(i&31)){vals[i>>5]=best;idx[i>>5]=id;}
    $|  __syncthreads();
    $|  if(i<8){
    $|    best=vals[i];id=idx[i];
    $|    for(int d=4;d;d>>=1){
    $|      float v=__shfl_xor_sync(0xff,best,d);
    $|      int k=__shfl_xor_sync(0xff,id,d);
    $|      if(v>best||(v==best&&k<id)){best=v;id=k;}
    $|    }
    $|    if(!i){
    $|      reinterpret_cast<float*>(p->tx)[0]=best;
    $|      reinterpret_cast<int*>(p->tx)[1]=id+off;
    $|    }
    $|  }
    $|  __syncthreads();
    $|  float peak=reinterpret_cast<float*>(p->tx)[0];
    $|  float mass=0.f;
    $|  for(int j=i;j<4040;j+=256){
    $|    mass+=__expf(float(__ldg(x+cand[j]))-peak);
    $|  }
    $|  mass=sum256(mass);
    $|  if(!i)reinterpret_cast<float*>(p->tx)[2]=mass;
    $|  const uint4* other=exchange_pair(p,1);
    $|  if(!i){
    $|    float lv=reinterpret_cast<float*>(p->tx)[0];
    $|    int li=reinterpret_cast<int*>(p->tx)[1];
    $|    float pv=reinterpret_cast<const float*>(other)[0];
    $|    int pi=reinterpret_cast<const int*>(other)[1];
    $|    mtp_ids[R+1]=(pv>lv||(pv==lv&&pi<li))?pi:li;
    $|    float pm=reinterpret_cast<const float*>(other)[2], peak2=fmaxf(lv,pv);
    $|    float total=mass*__expf(lv-peak2)+pm*__expf(pv-peak2);
    $|    mtp_ids[6+R]=__float_as_int(1.f/total);
    $|  }
    $|}
    $|#define DRAFT_PICK(R) OP draft_pick_##R(const Pair* p,const B* y,const int* c,int* ids){draft_pick_impl<R>(p,y,c,ids);}
    $|DRAFT_PICK(1)
    $|DRAFT_PICK(2)
    $|DRAFT_PICK(3)
    $|DRAFT_PICK(4)
    $|OP verify_descriptor(const Pair* p,uint4* msg){
    $|  int i=threadIdx.x;
    $|  if(i<2)p->tx[i]=p->rank?make_uint4(0,0,0,0):msg[i];
    $|  const uint4* reply=exchange_pair(p,2);
    $|  if(p->rank && i<2)msg[i]=reply[i];
    $|}
    $|
    $|// Split a 5120-column dot into four independent 1280-column blocks.
    $|// Four warps within each block each perform twenty k16 iterations.
    $|template<int HB>
    $|__device__ __forceinline__ void gate_routed(
    $|    const char* b,const Matrix* m,const int* ue,const int* count,
    $|    const int* members,const __half* hx,float* out,int job,int part,int branch){
    $|  int e=ue[job];
    $|  if(e<0)return;
    $|  Matrix mat=m[3*e+branch];
    $|  if(mat.bits!=HB)return;
    $|  int warp=threadIdx.x/32,lane=threadIdx.x%32,g=lane/4,t=lane%4;
    $|  __shared__ int rows[8],slots[8],offset[8];
    $|  int n=load_members(count,members,job,branch,rows,slots,offset);
    $|  constexpr int words=HB*4, vectors=8*words/4, lines=(vectors+31)/32;
    $|  constexpr int pitch=1152/16*words;
    $|  const auto tr=(const unsigned*)(b+mat.tr)+(part*80+warp*20)*pitch+blockIdx.x*(8*words);
    $|  const auto x=g<n?hx+(long long)offset[g]*H+1280*part+320*warp+2*t:nullptr;
    $|  __shared__ __align__(16) unsigned stage[4][8*words];
    $|  unsigned long long cold,hot;
    $|  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;":"=l"(cold));
    $|  asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;":"=l"(hot));
    $|  uint4 cache[2][lines];
    $|  unsigned a[2],c[2];
    $|  auto issue=[&](int z,int k){
    $|    #pragma unroll
    $|    for(int i=0;i<lines;i++)if(32*i+lane<vectors){
    $|      auto &v=cache[z][i];
    $|      asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3},[%4],%5;"
    $|         :"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"l"(tr+k*pitch+4*(i*32+lane)),"l"(cold));
    $|    }
    $|    a[z]=c[z]=0;
    $|    if(x){
    $|      asm volatile("ld.global.L2::cache_hint.u32 %0,[%1],%2;":"=r"(a[z]):"l"(x+16*k),"l"(hot));
    $|      asm volatile("ld.global.L2::cache_hint.u32 %0,[%1],%2;":"=r"(c[z]):"l"(x+16*k+8),"l"(hot));
    $|    }
    $|  };
    $|  float acc[8][4]={};
    $|  issue(0,0);issue(1,1);
    $|  #pragma unroll 1
    $|  for(int step=0;step<20;step+=2){
    $|    #pragma unroll
    $|    for(int z=0;z<2;z++){
    $|      __syncwarp();
    $|      #pragma unroll
    $|      for(int i=0;i<lines;i++)if(32*i+lane<vectors)
    $|        reinterpret_cast<uint4*>(stage[warp])[32*i+lane]=cache[z][i];
    $|      unsigned v=a[z],w=c[z];
    $|      if(step+2<20)issue(z,step+z+2);
    $|      __syncwarp();
    $|      #pragma unroll
    $|      for(int j=0;j<8;j++){
    $|        unsigned f[4];Packet<HB>(stage[warp]+words*j,lane).fragments(f);
    $|        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
    $|           "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
    $|           :"+f"(acc[j][0]),"+f"(acc[j][1]),"+f"(acc[j][2]),"+f"(acc[j][3])
    $|           :"r"(f[0]),"r"(f[2]),"r"(f[1]),"r"(f[3]),"r"(v),"r"(w));
    $|      }
    $|    }
    $|  }
    $|  // Store by logical row instead of by expert. Another CTA owns the activation.
    $|  __shared__ float z[4][6][128];
    $|  #pragma unroll
    $|  for(int r=0;r<2;r++)if(2*t+r<n){
    $|    #pragma unroll
    $|    for(int j=0;j<8;j++){
    $|      z[warp][2*t+r][16*j+g]=acc[j][r];
    $|      z[warp][2*t+r][16*j+8+g]=acc[j][r+2];
    $|    }
    $|  }
    $|  __syncthreads();
    $|  for(int r=0;r<n;r++){
    $|    int c=threadIdx.x;
    $|    float v=z[0][r][c]+z[1][r][c]+z[2][r][c]+z[3][r][c];
    $|    out[(offset[r]*4+part)*1152+blockIdx.x*128+c]=v;
    $|  }
    $|}
    $|
    $|template<int HB> __device__ __forceinline__ void gate_four(
    $|    const char* b,const Matrix* m,const int* ue,const int* count,
    $|    const int* members,const __half* hx,float* dst,float* dense,
    $|    const Pair* p,unsigned* tickets,__half* down){
    $|  // Grid (9, 8, 40): z=0..3 is shared expert 384 (32 CTAs = 16 parts x 2 branches,
    $|  // running FIRST while lf_prefetch_f_sh is hot in L2); z=4..39 is routed expert
    $|  // j=z-4 with Gate/Up interleaved in y=0..7 so partials consume & discard in L2.
    $|  const int tid=threadIdx.x;
    $|  const bool shared=blockIdx.z<4;
    $|  const int j=shared?36:(blockIdx.z-4);
    $|  const int e=shared?384:ue[j];
    $|  if(e<0)return;
    $|  if(!shared){
    $|    int branch=blockIdx.y&1, part=blockIdx.y>>1;
    $|    gate_routed<HB>(b,m,ue,count,members,hx,dst,j,part,branch);
    $|  }else{
    $|    int idx=blockIdx.z*8+blockIdx.y;
    $|    int branch=idx&1, part=idx>>1;
    $|    constexpr int k=H/16,n=1152;
    $|    auto tr=(const unsigned*)(b+m[3*384+branch].tr)+part*k*n*10/64;
    $|    auto x=hx+(12+branch)*H+part*k;
    $|    auto out=(B*)(dense+(branch*16+part)*n);
    $|    dot_mma<10,6,true,4,true>(tr,x,nullptr,out,k,n,14*16,0,32*n,n);
    $|  }
    $|  __threadfence();
    $|  __syncthreads();
    $|  __shared__ int final_tile;
    $|  if(tid==0){
    $|    unsigned last=shared?31:7;
    $|    final_tile=atomicInc(tickets+(shared?36:j)*9+blockIdx.x,last)==last;
    $|  }
    $|  __syncthreads();
    $|  if(!final_tile)return;
    $|  __threadfence();
    $|  const int warp=tid>>5, lane=tid&31;
    $|  const int shift=int(p->rank)*1152, base=blockIdx.x*128;
    $|  const int n=shared?6:count[j];
    $|  Matrix d0=m[3*e+0], d1=m[3*e+1], d2=m[3*e+2];
    $|  const __half* sv0=reinterpret_cast<const __half*>(b+d0.sv)+shift+base;
    $|  const __half* sv1=reinterpret_cast<const __half*>(b+d1.sv)+shift+base;
    $|  const __half* su2=reinterpret_cast<const __half*>(b+d2.su)+shift+base;
    $|  auto wht_reg=[&](float (&t)[4]){
    $|    #pragma unroll
    $|    for(int d=1;d<32;d*=2){
    $|      #pragma unroll
    $|      for(int q=0;q<4;q++){
    $|        float peer=__shfl_xor_sync(0xffffffffu,t[q],d);
    $|        t[q]=(lane&d)?peer-t[q]:t[q]+peer;
    $|      }
    $|    }
    $|    float a=t[0]+t[1], b0=t[0]-t[1], c0=t[2]+t[3], d3=t[2]-t[3];
    $|    t[0]=a+c0; t[1]=b0+d3; t[2]=a-c0; t[3]=b0-d3;
    $|  };
    $|  for(int h=warp;h<n;h+=4){
    $|    int pick=shared?6*h:members[j*8+h];
    $|    int r=pick/6, slot=shared?6:pick%6;
    $|    float gv[4]={}, uv[4]={};
    $|    #pragma unroll
    $|    for(int q=0;q<4;q++){
    $|      int c=base+32*q+lane;
    $|      if(shared){
    $|        const float* gp=dense+(r*32)*1152+c;
    $|        #pragma unroll
    $|        for(int s=0;s<16;s++){gv[q]+=ld_cg(gp+s*1152);uv[q]+=ld_cg(gp+(s+16)*1152);}
    $|      }else{
    $|        const float* gp=dst+(14*r+slot*2)*4*1152+c;
    $|        gv[q]=ld_cg(gp+0)+ld_cg(gp+1152)+ld_cg(gp+2304)+ld_cg(gp+3456);
    $|        uv[q]=ld_cg(gp+4608)+ld_cg(gp+5760)+ld_cg(gp+6912)+ld_cg(gp+8064);
    $|      }
    $|    }
    $|    wht_reg(gv);
    $|    wht_reg(uv);
    $|    float act[4];
    $|    #pragma unroll
    $|    for(int q=0;q<4;q++){
    $|      int i=32*q+lane;
    $|      B gb=B((gv[q]*(1.f/128.f))*float(__ldg(sv0+i)));
    $|      B ub=B((uv[q]*(1.f/128.f))*float(__ldg(sv1+i)));
    $|      act[q]=down_input(gb,ub,__ldg(su2+i));
    $|    }
    $|    wht128_reg_to_half(act,down+(long long)(r*7+slot)*1152+base);
    $|    __syncwarp();
    $|    if(shared){
    $|      const char* base_p=reinterpret_cast<const char*>(dense+(long long)(r*32+lane)*1152+base);
    $|      #pragma unroll
    $|      for(int blk=0;blk<4;blk++)discard_l2_128(base_p+blk*128);
    $|    }else{
    $|      int s=lane>>2, blk=lane&3;
    $|      const char* base_p=reinterpret_cast<const char*>(dst+(long long)((14*r+slot*2)*4+s)*1152+base)+blk*128;
    $|      discard_l2_128(base_p);
    $|    }
    $|  }
    $|}
    $|#define GATE_FOUR(HB) OP gate_split4_##HB(const char* b,const Matrix* m,const int* ue,const int* ct,const int* mem,const __half* x,float* dst,float* dense,const Pair* p,unsigned* ticket,__half* down){gate_four<HB>(b,m,ue,ct,mem,x,dst,dense,p,ticket,down);}
    $|GATE_FOUR(5)
    $|GATE_FOUR(6)
    $|
    $|// 160 independent K=128 tiles. Each CTA computes all three groups
    $|// of eight coefficients. The last block finishes all six rows; one warp
    $|// per row, no cross-SM spin or host synchronization.
    $|OP lf_overlap_mix(const B* x,const uint2* fn,const float* base,const float* scale,
    $|                float* partial,unsigned* ticket,float* result){
    $|  int lane=threadIdx.x&31, warp=threadIdx.x>>5;
    $|  int r=lane>>2,c=lane&3, part=blockIdx.x;
    $|  if(warp<3){
    $|    float d0=0,d1=0,d2=0,d3=0,sq=0;
    $|    const B* a=x+(r<6?r:0)*(4*H)+part*128+c*2;
    $|    const uint2* q=fn+(warp*1280+part*8)*32+lane;
    $|    #pragma unroll
    $|    for(int j=0;j<8;j++){
    $|      uint2 u=q[j*32];
    $|      unsigned b0=r<6?*reinterpret_cast<const unsigned*>(a+16*j):0;
    $|      unsigned b1=r<6?*reinterpret_cast<const unsigned*>(a+16*j+8):0;
    $|      if(!warp){
    $|        float s0=__uint_as_float(b0<<16),s1=__uint_as_float(b0&0xffff0000);
    $|        float s2=__uint_as_float(b1<<16),s3=__uint_as_float(b1&0xffff0000);
    $|        sq+=s0*s0+s1*s1+s2*s2+s3*s3;
    $|      }
    $|      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
    $|          :"+f"(d0),"+f"(d1),"+f"(d2),"+f"(d3):"r"(u.x),"r"(0u),"r"(u.y),"r"(0u),"r"(b0),"r"(b1));
    $|    }
    $|    float* tile=partial+part*6*32;
    $|    if(c<3){tile[64*c+warp*8+r]=d0;tile[64*c+32+warp*8+r]=d1;}
    $|    if(!warp){
    $|      sq+=__shfl_xor_sync(0xffffffff,sq,1);
    $|      sq+=__shfl_xor_sync(0xffffffff,sq,2);
    $|      if(!c && r<6)tile[32*r+24]=sq;
    $|    }
    $|  }
    $|  __threadfence();
    $|  __syncthreads();
    $|  __shared__ int last;
    $|  if(threadIdx.x==0)last=atomicInc(ticket,159)==159;
    $|  __syncthreads();
    $|  if(!last)return;
    $|  __threadfence();
    $|  float t[8]={};
    $|  if(lane<25){
    $|    const float* a=partial+32*warp+lane;
    $|    #pragma unroll 2
    $|    for(int j=0;j<160;j+=8){
    $|      #pragma unroll
    $|      for(int l=0;l<8;l++)t[l]+=ld_cg(a+(j+l)*192);
    $|    }
    $|  }
    $|  float z=((t[0]+t[1])+(t[2]+t[3]))+((t[4]+t[5])+(t[6]+t[7]));
    $|  __syncthreads();
    $|  for(int k=threadIdx.x;k<960;k+=192){
    $|    discard_l2_128(reinterpret_cast<const char*>(partial)+k*128);
    $|  }
    $|  float ss=__shfl_sync(0xffffffff,z,24);
    $|  float inv=rsqrtf(ss/(4*H)+1.e-20f);
    $|  float* row=result+25*warp;
    $|  if(lane==24)row[24]=ss;
    $|  if(lane<24){
    $|    z=z*inv*scale[lane<4?0:lane<8?1:2]+base[lane];
    $|    if(lane<8)row[lane]=lane<4?sig(z)+1.e-6f:2.f*sig(z);
    $|  }
    $|  float v=__shfl_sync(0xffffffff,z,(lane&15)+8);
    $|  float peak=fmaxf(v,__shfl_xor_sync(0xffffffff,v,2));
    $|  peak=fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,1));
    $|  v=expf(v-peak);
    $|  float den=v+__shfl_xor_sync(0xffffffff,v,2);
    $|  den+=__shfl_xor_sync(0xffffffff,den,1);
    $|  v=__fdividef(v,den)+1.e-6f;
    $|  #pragma unroll 2
    $|  for(int k=0;k<39;k++){
    $|    int stride=(k&1)?1:4;
    $|    den=v+__shfl_xor_sync(0xffffffff,v,2*stride);
    $|    den+=__shfl_xor_sync(0xffffffff,den,stride);
    $|    v=__fdividef(v,den+1.e-6f);
    $|  }
    $|  if(lane<16)row[8+lane]=v;
    $|}
    $|// A graph join is a no-op under sequential execution.
    $|OP lf_join_mix(const int*){}
    $|
    $|// Fused routed Down + shared Down (Split-K=4) + weighted combine_tp_shared epilogue
    $|// (grid_x=40, grid_y=40 [0..35 routed, 36..39 shared], grid_z=1, block_x=128).
    $|// Eliminates 80 launches/step and keeps partial/split L2-resident per 128-col tile.
    $|template<int HB>
    $|__device__ __forceinline__ void down_fused_impl(
    $|    const char* b,const Matrix* m,const int* ue,const int* u_count,
    $|    const int* u_slots,const __half* hx,B* partial,float* sh_tmp,
    $|    const float* weights,unsigned* tickets,float* oa_sum,const Pair* p){
    $|  const int job=blockIdx.y, tid=threadIdx.x;
    $|  bool wrote=false;
    $|  if(job<4){
    $|    int part=job;
    $|    Matrix d=m[3*384+2];
    $|    constexpr int k=1152/4, n=H;
    $|    const auto w=reinterpret_cast<const unsigned*>(b+d.tr)+(long long)(k*part)*n*10/64;
    $|    const __half* x=hx+(long long)6*1152+k*part;
    $|    B* out=reinterpret_cast<B*>(sh_tmp+(long long)part*n);
    $|    dot_mma<10,6,true,4,true>(w,x,nullptr,out,k,n,7*4,0,4*n,n);
    $|    wrote=true;
    $|  }else{
    $|    int rjob=job-4;
    $|    int e=ue[rjob];
    $|    if(e>=0){
    $|      Matrix d=m[3*e+2];
    $|      if(d.bits==HB){
    $|        __shared__ int s_ri[8], s_ds[8], s_hs[8];
    $|        int s_cnt=load_members(u_count,u_slots,rjob,2,s_ri,s_ds,s_hs);
    $|        const auto tr=(const unsigned*)(b+d.tr);
    $|        const auto sv=(const __half*)(b+d.sv);
    $|        dot_mma_grouped<HB,false>(tr,hx,sv,partial,nullptr,1152,0,1152,H,H,0,7,0,s_cnt,s_ri,s_ds,s_hs);
    $|        wrote=true;
    $|      }
    $|    }
    $|  }
    $|  if(wrote)__threadfence();
    $|  __syncthreads();
    $|  __shared__ int final_tile;
    $|  if(tid==0)final_tile=atomicInc(tickets+blockIdx.x,39)==39;
    $|  __syncthreads();
    $|  if(!final_tile)return;
    $|  __threadfence();
    $|  const int warp=tid>>5, lane=tid&31, base=blockIdx.x*128;
    $|  Matrix d=m[3*384+2];
    $|  const __half* sv=reinterpret_cast<const __half*>(b+d.sv)+base;
    $|  for(int r=warp;r<6;r+=4){
    $|    float t[4];
    $|    #pragma unroll
    $|    for(int q=0;q<4;q++){
    $|      int c=base+32*q+lane;
    $|      const float* src=sh_tmp+(long long)(r*4)*H+c;
    $|      t[q]=ld_cg(src)+ld_cg(src+H)+ld_cg(src+2*H)+ld_cg(src+3*H);
    $|    }
    $|    #pragma unroll
    $|    for(int dd=1;dd<32;dd*=2){
    $|      #pragma unroll
    $|      for(int q=0;q<4;q++){
    $|        float peer=__shfl_xor_sync(0xffffffffu,t[q],dd);
    $|        t[q]=(lane&dd)?peer-t[q]:t[q]+peer;
    $|      }
    $|    }
    $|    float a=t[0]+t[1], b0=t[0]-t[1], c0=t[2]+t[3], d3=t[2]-t[3];
    $|    float v[4]={a+c0,b0+d3,a-c0,b0-d3};
    $|    const float* wr=weights+(long long)r*6;
    $|    float w0=wr[0],w1=wr[1],w2=wr[2],w3=wr[3],w4=wr[4],w5=wr[5];
    $|    const B* pr=partial+(long long)r*7*H+base;
    $|    #pragma unroll
    $|    for(int q=0;q<4;q++){
    $|      int i=32*q+lane;
    $|      float sh=float(B((v[q]*(1.f/128.f))*float(__ldg(sv+i))));
    $|      if(w0!=0.f)sh+=w0*float(pr[0*H+i]);
    $|      if(w1!=0.f)sh+=w1*float(pr[1*H+i]);
    $|      if(w2!=0.f)sh+=w2*float(pr[2*H+i]);
    $|      if(w3!=0.f)sh+=w3*float(pr[3*H+i]);
    $|      if(w4!=0.f)sh+=w4*float(pr[4*H+i]);
    $|      if(w5!=0.f)sh+=w5*float(pr[5*H+i]);
    $|      long long out_idx=(long long)r*H+base+i;
    $|      oa_sum[out_idx]=sh;
    $|      reinterpret_cast<float*>(p->tx)[out_idx]=sh;
    $|    }
    $|    __syncwarp();
    $|    if(lane<16){
    $|      int s=lane>>2, blk=lane&3;
    $|      discard_l2_128(reinterpret_cast<const char*>(sh_tmp+(long long)(r*4+s)*H+base)+blk*128);
    $|    }
    $|    if(lane<12){
    $|      int sl=lane>>1, blk=lane&1;
    $|      discard_l2_128(reinterpret_cast<const char*>(partial+(long long)(r*7+sl)*H+base)+blk*128);
    $|    }
    $|  }
    $|}
    $|#define DOWN_FUSED(HB) OP down_fused_hb##HB(const char* b,const Matrix* m,const int* ue,const int* uc,const int* us,const __half* hx,B* partial,float* sh_tmp,const float* prob,unsigned* ticket,float* y,const Pair* p){down_fused_impl<HB>(b,m,ue,uc,us,hx,partial,sh_tmp,prob,ticket,y,p);}
    $|DOWN_FUSED(5)
    $|DOWN_FUSED(6)
    $|// Fused DSpark MTP Down + shared Down (Split-K=4) + weighted combine (5 rows, 15 routed + 4 shared = 19).
    $|OP down_fused_hb8_draft(
    $|    const char* b,const Matrix* m,const int* ue,const int* u_count,
    $|    const int* u_slots,const __half* hx,B* partial,float* sh_tmp,
    $|    const float* weights,unsigned* tickets,float* oa_sum,const Pair* p){
    $|  const int job=blockIdx.y, tid=threadIdx.x;
    $|  bool wrote=false;
    $|  if(job<4){
    $|    int part=job;
    $|    Matrix d=m[3*384+2];
    $|    constexpr int k=1152/4, n=H;
    $|    const auto w=reinterpret_cast<const unsigned*>(b+d.tr)+(long long)(k*part)*n*8/64;
    $|    const __half* x=hx+(long long)6*1152+k*part;
    $|    B* out=reinterpret_cast<B*>(sh_tmp+(long long)part*n);
    $|    dot_mma<8,5,true,4,true>(w,x,nullptr,out,k,n,7*4,0,4*n,n);
    $|    wrote=true;
    $|  }else{
    $|    int rjob=job-4;
    $|    int e=ue[rjob];
    $|    if(e>=0){
    $|      Matrix d=m[3*e+2];
    $|      if(d.bits==8){
    $|        __shared__ int s_ri[8], s_ds[8], s_hs[8];
    $|        int s_cnt=load_members(u_count,u_slots,rjob,2,s_ri,s_ds,s_hs);
    $|        const auto tr=(const unsigned*)(b+d.tr);
    $|        const auto sv=(const __half*)(b+d.sv);
    $|        dot_mma_grouped<8,false>(tr,hx,sv,partial,nullptr,1152,0,1152,H,H,0,7,0,s_cnt,s_ri,s_ds,s_hs);
    $|        wrote=true;
    $|      }
    $|    }
    $|  }
    $|  if(wrote)__threadfence();
    $|  __syncthreads();
    $|  __shared__ int final_tile;
    $|  if(tid==0)final_tile=atomicInc(tickets+blockIdx.x,18)==18;
    $|  __syncthreads();
    $|  if(!final_tile)return;
    $|  __threadfence();
    $|  const int warp=tid>>5, lane=tid&31, base=blockIdx.x*128;
    $|  Matrix d=m[3*384+2];
    $|  const __half* sv=reinterpret_cast<const __half*>(b+d.sv)+base;
    $|  for(int r=warp;r<5;r+=4){
    $|    float t[4];
    $|    #pragma unroll
    $|    for(int q=0;q<4;q++){
    $|      int c=base+32*q+lane;
    $|      const float* src=sh_tmp+(long long)(r*4)*H+c;
    $|      t[q]=ld_cg(src)+ld_cg(src+H)+ld_cg(src+2*H)+ld_cg(src+3*H);
    $|    }
    $|    #pragma unroll
    $|    for(int dd=1;dd<32;dd*=2){
    $|      #pragma unroll
    $|      for(int q=0;q<4;q++){
    $|        float peer=__shfl_xor_sync(0xffffffffu,t[q],dd);
    $|        t[q]=(lane&dd)?peer-t[q]:t[q]+peer;
    $|      }
    $|    }
    $|    float a=t[0]+t[1], b0=t[0]-t[1], c0=t[2]+t[3], d3=t[2]-t[3];
    $|    float v[4]={a+c0,b0+d3,a-c0,b0-d3};
    $|    const float* wr=weights+(long long)r*6;
    $|    float w0=wr[0],w1=wr[1],w2=wr[2];
    $|    const B* pr=partial+(long long)r*7*H+base;
    $|    #pragma unroll
    $|    for(int q=0;q<4;q++){
    $|      int i=32*q+lane;
    $|      float sh=float(B((v[q]*(1.f/128.f))*float(__ldg(sv+i))));
    $|      if(w0!=0.f)sh+=w0*float(pr[0*H+i]);
    $|      if(w1!=0.f)sh+=w1*float(pr[1*H+i]);
    $|      if(w2!=0.f)sh+=w2*float(pr[2*H+i]);
    $|      long long out_idx=(long long)r*H+base+i;
    $|      oa_sum[out_idx]=sh;
    $|      reinterpret_cast<float*>(p->tx)[out_idx]=sh;
    $|    }
    $|    __syncwarp();
    $|    if(lane<16){
    $|      int s=lane>>2, blk=lane&3;
    $|      discard_l2_128(reinterpret_cast<const char*>(sh_tmp+(long long)(r*4+s)*H+base)+blk*128);
    $|    }
    $|    if(lane<12){
    $|      int sl=lane>>1, blk=lane&1;
    $|      discard_l2_128(reinterpret_cast<const char*>(partial+(long long)(r*7+sl)*H+base)+blk*128);
    $|    }
    $|  }
    $|}
  code
}
