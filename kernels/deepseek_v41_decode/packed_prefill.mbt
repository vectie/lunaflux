///|
fn packed_prefill() -> String {
  let code =
    $|#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    $|// WHT and rounding are the same as transform_h followed by e4_fragment.
    $|// Store one B register pair per lane of each 8-row x K32 fragment.
    $|__device__ __forceinline__ unsigned e4_quad(uint2 v) {
    $|  unsigned short a,b;
    $|  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(a) : "r"(v.x));
    $|  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(b) : "r"(v.y));
    $|  return unsigned(a)|(unsigned(b)<<16);
    $|}
    $|OP transform_e4(const char* base,const Matrix* m,const B* x,uint2* packed,const Pair* pair){
    $|  __shared__ float tmp[128];
    $|  __shared__ __align__(16) __half h[128];
    $|  int i=threadIdx.x,k=gridDim.x*128,r=blockIdx.y;
    $|  int s=blockIdx.z+(gridDim.z==4?int(pair->rank)*4:0);
    $|  int row=gridDim.z==4?r*8+s:r;
    $|  int c=128*blockIdx.x+i;
    $|  float v=float(x[row*k+c])*float(((const __half*)(base+m[s].su))[c]);
    $|  h[i]=__float2half_rn(wht(v,tmp));
    $|  __syncthreads();
    $|  if(i<16){
    $|    int t=i/4, j=t*32+(i%4)*4;
    $|    int off=(((r/8*gridDim.z+blockIdx.z)*(k/32)+blockIdx.x*4+t)*32)+(r%8)*4+i%4;
    $|    packed[off]=make_uint2(e4_quad(*(const uint2*)(h+j)),e4_quad(*(const uint2*)(h+j+16)));
    $|  }
    $|}
    $|// One-time EXL3 -> native A register order. Each rank keeps only the
    $|// columns or four output groups it actually consumes. Decode keeps EXL3.
    $|template<int HB>
    $|__device__ __forceinline__ void pack_a(const char* base,const Matrix* m,uint4* a,const Pair* p){
    $|  int lane=threadIdx.x&31, w=threadIdx.x/32;
    $|  int z=blockIdx.z+(gridDim.z==4?int(p->rank)*4:0);
    $|  bool split=gridDim.x==128;
    $|  int nt=gridDim.x*8*(split?2:1);
    $|  int col=(blockIdx.x+(split?int(p->rank)*128:0))*8+w;
    $|  const unsigned* tr=(const unsigned*)(base+m[z].tr);
    $|  unsigned lo[4], hi[4];
    $|  const unsigned* t=tr+((2*blockIdx.y)*nt+col)*(4*HB);
    $|  Packet<HB>(t,lane).fragments(lo);
    $|  Packet<HB>(t+nt*(4*HB),lane).fragments(hi);
    $|  int tile=(blockIdx.z*gridDim.x+blockIdx.x)*gridDim.y+blockIdx.y;
    $|  a[tile*256+threadIdx.x]=make_uint4(e4_fragment(lo[0],lo[1]),e4_fragment(lo[2],lo[3]),
    $|                                     e4_fragment(hi[0],hi[1]),e4_fragment(hi[2],hi[3]));
    $|}
    $|#define PACK_A(HB) OP prefill_pack_##HB(const char* b,const Matrix* m,uint4* a,const Pair* p){pack_a<HB>(b,m,a,p);}
    $|PACK_A(5)
    $|PACK_A(6)
    $|PACK_A(8)
    $|PACK_A(10)
    $|PACK_A(12)
    $|#undef PACK_A
    $|// Eight warps, each owning 64 rows x 32 channels. Every weight
    $|// fragment feeds eight MMAs. Warp groups reunite for the output WHT.
    $|OP prefill_gemm(const char* base,const Matrix* m,const uint4* __restrict__ a,
    $|                const uint2* __restrict__ b,B* y,const Pair* pair,const int* t){
    $|  int warp=threadIdx.x/32,lane=threadIdx.x%32;
    $|  int slot=gridDim.z==4?blockIdx.z+int(pair->rank)*4:0;
    $|  int cols=gridDim.x*128;
    $|  bool split=cols==16384;
    $|  int stride=split?32768:gridDim.z==4?8192:cols;
    $|  int col=blockIdx.x*128+(split?int(pair->rank)*16384:slot*1024);
    $|  int nk=(gridDim.z==4?4096:split||cols==4096?1280:5120)/32;
    $|  int rows=t[3],first=blockIdx.y*128+(warp/4)*64;
    $|  const uint4* wa=a+((blockIdx.z*gridDim.x+blockIdx.x)*nk)*256+(warp%4)*64+lane;
    $|  float d[8][2][4]={};
    $|  #pragma unroll 2
    $|  for(int j=0;j<nk;j++){
    $|    uint4 f[2]={__ldg(wa+j*256),__ldg(wa+j*256+32)};
    $|    #pragma unroll
    $|    for(int g=0;g<8;g++){
    $|      int r=first+8*g;
    $|      int i=(((r/8)*gridDim.z+blockIdx.z)*nk+j)*32+lane;
    $|      uint2 v=r+lane/4<rows?__ldg(b+i):make_uint2(0,0);
    $|      #pragma unroll
    $|      for(int u=0;u<2;u++){
    $|        asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
    $|          "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
    $|          :"+f"(d[g][u][0]),"+f"(d[g][u][1]),"+f"(d[g][u][2]),"+f"(d[g][u][3])
    $|          :"r"(f[u].x),"r"(f[u].y),"r"(f[u].z),"r"(f[u].w),"r"(v.x),"r"(v.y));
    $|      }
    $|    }
    $|  }
    $|  __shared__ float out[2][8][128];
    $|  auto &tile=out[warp/4];
    $|  const __half* sv=(const __half*)(base+m[slot].sv)+col-slot*1024;
    $|  #pragma unroll
    $|  for(int g=0;g<8;g++){
    $|    __syncthreads();
    $|    #pragma unroll
    $|    for(int u=0;u<2;u++){
    $|      int r=2*(lane%4),c=32*(warp%4)+16*u+lane/4;
    $|      tile[r][c]=d[g][u][0];tile[r+1][c]=d[g][u][1];
    $|      tile[r][c+8]=d[g][u][2];tile[r+1][c+8]=d[g][u][3];
    $|    }
    $|    __syncthreads();
    $|    for(int i=warp%4;i<8;i+=4){
    $|      int r=first+8*g+i;
    $|      if(r<rows)store_wht128(tile[i],sv,y+(long long)r*stride+col);
    $|    }
    $|  }
    $|}
    $|#endif
  code
}
