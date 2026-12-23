///|
fn dense_prefill() -> String {
  let code =
    $|// One CTA produces 128 rows by 128 channels. Keep FP16 weights in their
    $|// decode layout. The tile in shared memory is reused by both warp halves.
    $|struct EngTile {
    $|  __align__(16) unsigned short w[128][40], x[128][40];
    $|};
    $|__device__ __forceinline__ void eng_load(EngTile* tile,const __half* w,const B* x,int k,int rows){
    $|  int i=threadIdx.x, col=8*(i&3);
    $|  #pragma unroll
    $|  for(int r=i>>2;r<128;r+=64){
    $|    unsigned dw=__cvta_generic_to_shared(&tile->w[r][col]);
    $|    unsigned dx=__cvta_generic_to_shared(&tile->x[r][col]);
    $|    const __half* ws=w+r*6144+k+col;
    $|    const B* xs=x+(r<rows?r:0)*6144+k+col;
    $|    asm volatile("cp.async.cg.shared.global [%0],[%1],16;"::"r"(dw),"l"(ws):"memory");
    $|    asm volatile("cp.async.cg.shared.global [%0],[%1],16,%2;"::"r"(dx),"l"(xs),"r"(r<rows?16:0):"memory");
    $|  }
    $|}
    $|__device__ __forceinline__ uint4 eng_fragment(const unsigned short* p){
    $|  uint4 v;
    $|  unsigned addr=__cvta_generic_to_shared(p);
    $|  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
    $|               :"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"r"(addr):"memory");
    $|  return v;
    $|}
    $|__device__ __forceinline__ void eng_mma(float (&v)[4],uint4 a,unsigned x,unsigned y){
    $|  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
    $|    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
    $|    :"+f"(v[0]),"+f"(v[1]),"+f"(v[2]),"+f"(v[3])
    $|    :"r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(x),"r"(y));
    $|}
    $|OP prefill_eng_bf16(const B* x,const __half* w,B* y,const Pair* pair,const int* tok){
    $|  __shared__ EngTile stages[2];
    $|  const int lane=threadIdx.x%32,warp=threadIdx.x/32;
    $|  const int wc=32*(warp%4),wr=64*(warp/4);
    $|  const int row=128*blockIdx.y, col=128*blockIdx.x, rows=tok[3]-row;
    $|  if(rows<=0)return;
    $|  w+=col*6144;x+=row*6144;
    $|  float d[2][8][4]={};
    $|  eng_load(stages,w,x,0,rows);
    $|  asm volatile("cp.async.commit_group;":::"memory");
    $|  #pragma unroll 1
    $|  for(int k=0;k<6144;k+=32){
    $|    int stage=(k/32)&1;
    $|    if(k+32<6144)eng_load(stages+(1-stage),w,x,k+32,rows);
    $|    // Commit an empty group on the last iteration to drain the live copy.
    $|    asm volatile("cp.async.commit_group; cp.async.wait_group 1;":::"memory");
    $|    __syncthreads();
    $|    #pragma unroll
    $|    for(int t=0;t<32;t+=16){
    $|      uint4 a[2];
    $|      #pragma unroll
    $|      for(int i=0;i<2;i++){
    $|        uint4 h=eng_fragment(&stages[stage].w[wc+16*i+(lane&15)][t+8*(lane>>4)]);
    $|        a[i]=make_uint4(f16x2_to_bf16x2(h.x),f16x2_to_bf16x2(h.y),
    $|                        f16x2_to_bf16x2(h.z),f16x2_to_bf16x2(h.w));
    $|      }
    $|      #pragma unroll
    $|      for(int j=0;j<4;j++){
    $|        uint4 b=eng_fragment(&stages[stage].x[wr+16*j+(lane&7)+8*(lane>>4)][t+8*((lane>>3)&1)]);
    $|        #pragma unroll
    $|        for(int i=0;i<2;i++){
    $|          eng_mma(d[i][2*j],a[i],b.x,b.y);
    $|          eng_mma(d[i][2*j+1],a[i],b.z,b.w);
    $|        }
    $|      }
    $|    }
    $|    __syncthreads();
    $|  }
    $|  const int shift=int(pair->rank)*12800+col+wc+(lane>>2);
    $|  #pragma unroll
    $|  for(int j=0;j<8;j++){
    $|    int r=wr+j*8+2*(lane&3);
    $|    #pragma unroll
    $|    for(int i=0;i<2;i++){
    $|      #pragma unroll
    $|      for(int b=0;b<2;b++){
    $|        if(r+b<rows){
    $|          B* out=y+(row+r+b)*25600+shift+i*16;
    $|          out[0]=B(d[i][j][b]);out[8]=B(d[i][j][b+2]);
    $|        }
    $|      }
    $|    }
    $|  }
    $|}
    $|// At startup lay out 24 HC rows as three consecutive 8-channel planes.
    $|// Each warp later consumes one aligned uint2 per lane per plane and K16.
    $|OP pack_mix_bf16(const float* fn,uint2* dst){
    $|  const int lane=threadIdx.x%32, group=blockIdx.x, k=blockIdx.y*8+threadIdx.x/32;
    $|  const float* p=fn+(group*8+lane/4)*(4*H)+k*16+2*(lane%4);
    $|  __nv_bfloat162 a=__float22bfloat162_rn(make_float2(p[0],p[1]));
    $|  __nv_bfloat162 b=__float22bfloat162_rn(make_float2(p[8],p[9]));
    $|  dst[(group*(4*H/16)+k)*32+lane]=make_uint2(*reinterpret_cast<unsigned*>(&a),*reinterpret_cast<unsigned*>(&b));
    $|}
  code
}
