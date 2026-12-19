///|
/// Immutable, validated lowering contract for NVFP4 -> BF16 MMA expert banks.
/// Shared by `prepare_bank`, `gate_up`, and `down` so bank layout and readers
/// can never drift via `#ifdef LF_*` preprocessor flags.
#derive(Debug, Eq)
pub(all) struct ExpertMmaLowering {
  interleaved : Bool
  sector_aligned : Bool
  cta_bank : Bool
  cta_waves : Bool
  compact_word : Bool
  double_buffer : Bool
  gate_transpose : Bool
  down_pairs : Bool
  prompt_local : Bool
  resident_grid : Bool
}

///|
pub fn ExpertMmaLowering::default() -> ExpertMmaLowering {
  {
    interleaved: true,
    sector_aligned: true,
    cta_bank: true,
    cta_waves: true,
    compact_word: true,
    double_buffer: true,
    gate_transpose: true,
    down_pairs: true,
    prompt_local: true,
    resident_grid: true,
  }
}

///|
/// One warp consumes 32 output channels by 32 input columns. Its record
/// has 512 bytes of packed values and 64 bytes of E4M3 block scales.
/// The interleaved bank has two adjacent K32 records, then both global
/// multipliers after the last pair. The down plane and total size are fixed.
fn bf16_mma_bank(
  plan : @precision_ir.ExpertMlpPrecision,
  symbol : String,
  lowering~ : ExpertMmaLowering = ExpertMmaLowering::default(),
) -> String raise {
  let (_, hidden, mid, _, _) = plan.geometry()
  let bytes = hidden.to_int64() * mid.to_int64() / 2L
  let span = bytes + bytes / 8L
  guard !lowering.sector_aligned || lowering.interleaved else {
    raise @precision_ir.PrecisionPlanError::NoImplementation
  }
  for i, w in plan.weights() {
    let r = w.representation()
    let layout = @precision_ir.packed_buffer_layout(r)
    guard r.format() == NvFp4 &&
      layout.scales_offset() == Some(bytes) &&
      layout.global_scale_offset() == Some(span) &&
      plan.weight_offsets()[i] == i.to_int64() * (span + 16L) &&
      plan.expert_stride() == 3L * (span + 16L) else {
      raise @precision_ir.PrecisionPlanError::NoImplementation
    }
  }
  let sector_pad = if lowering.sector_aligned {
    (
      $| const int pad=(uintptr_t)src&16;
      $| if(!tid){
      $|  if(pad)*(uint4*)dst=make_uint4(0,0,0,0);
      $|  else *(uint4*)(dst+\{3L * span + 32L}ULL)=make_uint4(0,0,0,0);
      $|  *(uint4*)(dst+pad+\{2L * span + 16L}ULL)=make_uint4(0,0,0,0);
      $| }
      $| dst+=pad;
    )
  } else {
    ""
  }
  let physical_expr = if lowering.cta_bank {
    (
      $|   const unsigned long long physical=K%32==0 && (p==2?\{hidden}:\{mid})%128==0
      $|     ? (tile/(K/8))*(K/8)+4*k+(tile/(K/32))%4 : tile;
    )
  } else {
    "   const unsigned long long physical=tile;"
  }
  let record_expr = if lowering.interleaved {
    "   unsigned *record=(unsigned*)(p<2?dst+(physical*2+p)*576:b+physical*576);"
  } else {
    "   unsigned *record=(unsigned*)(b+physical*576);"
  }
  let compact_pack = if lowering.compact_word {
    (
      $|    unsigned v=words[j];
      $|    words[j]=((v&0x00070007u)<<6)|((v&0x00080008u)<<12)
      $|            |((v&0x00700070u)>>1)|((v&0x00800080u)<<5)
      $|            |((v&0x07000700u)>>8)|((v&0x08000800u)>>2)
      $|            |((v&0x30003000u)>>2)|((v&0xc000c000u)>>1);
    )
  } else {
    ""
  }
  let down_scales = if lowering.down_pairs {
    (
      $|   if(p==2){
      $|    unsigned short pair=0;
      $|    #pragma unroll
      $|    for(int j=0;j<2;j++){
      $|     int h=t/2,c=2*(t%2)+j;
      $|     pair|=unsigned(a[\{bytes}ULL+(col+8*c+g)*(K/16)+2*k+h])<<(8*j);
      $|    }
      $|    ((unsigned short*)(record+128))[lane]=pair;
      $|   }else
    )
  } else {
    ""
  }
  let global_scales = if lowering.sector_aligned {
    (
      $|  if(!tid){
      $|   unsigned *scales=(unsigned*)(dst+\{2L * span}ULL);
      $|   scales[p]=*(const unsigned*)(a+\{span}ULL);
      $|   if(!p)scales[3]=0;
      $|  }
    )
  } else {
    let interleave_fix = if lowering.interleaved {
      "  if(p==0)scale=dst+\{2L * span}ULL;"
    } else {
      ""
    }
    (
      $|  unsigned char *scale=b+\{span}ULL;
      $|\{interleave_fix}
      $|  if(!tid)((uint4*)scale)[0]=make_uint4(*(const unsigned*)(a+\{span}ULL),0,0,0);
    )
  }
  (
    $|extern "C" __global__ void \{symbol}_prepare_bank(const unsigned char *src,unsigned char *dst){
    $| const int tid=blockIdx.x*blockDim.x+threadIdx.x,lane=tid%32,g=lane/4,t=lane%4;
    $|\{sector_pad}
    $| for(int p=0;p<3;p++){
    $|  const int K=p==2?\{mid}:\{hidden};
    $|  const unsigned char *a=src+p*\{span + 16L}ULL;
    $|  unsigned char *b=dst+p*\{span + 16L}ULL;
    $|  for(unsigned long long tile=tid/32;tile<\{bytes / 512L}ULL;tile+=gridDim.x*blockDim.x/32){
    $|   const unsigned long long col=(tile/(K/32))*32,k=tile%(K/32);
    $|\{physical_expr}
    $|\{record_expr}
    $|   unsigned words[4];
    $|   #pragma unroll
    $|   for(int j=0;j<4;j++){
    $|    const unsigned char *q=a+(col+8*j+g)*(K/2)+16*k+t;
    $|    unsigned w=q[0]|(q[4]<<8)|(unsigned(q[8])<<16)|(unsigned(q[12])<<24);
    $|    words[j]=(w&0x0f0fu)|((w>>12)&0xf0f0u)|((w<<12)&0x0f0f0000u)|(w&0xf0f00000u);
    $|\{compact_pack}
    $|   }
    $|   ((uint4*)record)[lane]=make_uint4(words[0],words[1],words[2],words[3]);
    $|\{down_scales}
    $|   if(g<2){
    $|    unsigned scales=0;
    $|    #pragma unroll
    $|    for(int j=0;j<4;j++){
    $|     const unsigned char *q=a+\{bytes}ULL+(col+8*j+2*t)*(K/16)+2*k+g;
    $|     scales=unsigned(q[0])|(unsigned(q[K/16])<<8);
    $|     ((unsigned short*)(record+128))[t*8+g*4+j]=scales;
    $|    }
    $|   }
    $|  }
    $|\{global_scales}
    $| }
    $|}
    $|extern "C" __global__ void \{symbol}_prepare_bank_copy(const uint4 *a,uint4 *b){
    $| for(unsigned long long i=blockIdx.x*blockDim.x+threadIdx.x;i<\{plan.expert_stride() / 16L}ULL;i+=gridDim.x*blockDim.x)b[i]=a[i];
    $|}
  )
}

///|
/// The pair at a given nibble shift occupies identical bits in both halves.
/// Scale a signed BF16 subnormal by 2^126 to decode E2M1 exactly, including
/// its smallest nonzero magnitude. Each independent K16 dot starts at zero.
fn bf16_mma_helpers(
  lowering~ : ExpertMmaLowering = ExpertMmaLowering::default(),
) -> String {
  let decode_body = if lowering.compact_word {
    (
      $| unsigned x;
      $| if constexpr(J<3)x=(v<<(3*J))&0x81c081c0u;
      $| else x=((v>>4)&0x00c000c0u)|((v>>5)&0x01000100u)|((v<<1)&0x80008000u);
      $| unsigned out;
      $| asm("mul.rn.bf16x2 %0,%1,%2;" : "=r"(out) : "r"(x),"r"(0x7e807e80u));
      $| return out;
    )
  } else {
    " return lf_unpack_pair(v>>(4*J));"
  }
  let resident_decl = if lowering.resident_grid {
    "extern \"C\" { __device__ unsigned char lf_resident_grid_v1; }"
  } else {
    ""
  }
  let stream_helper = if lowering.compact_word {
    (
      $|__device__ __forceinline__ uint4 lf_stream_record(const uint4 *p){
      $| uint4 x;
      $| asm("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
      $|  : "=r"(x.x),"=r"(x.y),"=r"(x.z),"=r"(x.w):"l"(p));
      $| return x;
      $|}
    )
  } else {
    ""
  }
  let bank_block_body = if lowering.cta_bank {
    (
      $| if constexpr(((STEP-16)*16LL/(9LL*K))%128==0)
      $|  return (tile/4)*(K/8)+k*4+(tile%4);
      $| return tile*(K/32)+k;
    )
  } else {
    " return tile*(K/32)+k;"
  }
  let record_body = if lowering.interleaved {
    (
      $| if constexpr(M==2)return (const uint4*)(base+(block*2+m)*576);
      $| return (const uint4*)(base+block*576+m*STEP);
    )
  } else {
    " return (const uint4*)(base+block*576+m*STEP);"
  }
  let load_bits = if lowering.compact_word {
    "  dst.bits[m]=lf_stream_record(record+lane);"
  } else {
    "  dst.bits[m]=__ldg(record+lane);"
  }
  let load_tile_bits = if lowering.compact_word {
    "   v[m]=lf_stream_record(record+lane);"
  } else {
    "   v[m]=record[lane];"
  }
  let narrow_factors = if lowering.down_pairs {
    (
      $|  if constexpr(M==1){
      $|   uint2 f=__ldg((const uint2*)(record+32)+lane/4);
      $|   dst.factors[m]=make_uint4(f.x,f.y,0,0);
      $|  }else
      $|  dst.factors[m]=__ldg(record+32+lane/8);
    )
  } else {
    "  dst.factors[m]=__ldg(record+32+lane/8);"
  }
  let narrow_sf = if lowering.down_pairs {
    (
      $|     if constexpr(M==1)sf.__x=((unsigned short*)&factors[m])[h*2+j/2];
      $|     else
      $|     sf.__x=(unsigned short)__byte_perm(((unsigned*)&factors[m])[h*2+j/2],0,pick);
    )
  } else {
    "     sf.__x=(unsigned short)__byte_perm(((unsigned*)&factors[m])[h*2+j/2],0,pick);"
  }
  let tile_scales = if lowering.down_pairs {
    (
      $|   if constexpr(M==1){
      $|    uint4 f=record[32+t];
      $|    s[m]=make_uint4(__byte_perm(f.x,f.z,0x5140),__byte_perm(f.x,f.z,0x7362),
      $|                    __byte_perm(f.y,f.w,0x5140),__byte_perm(f.y,f.w,0x7362));
      $|   }else
      $|   s[m]=record[32+t];
    )
  } else {
    "   s[m]=record[32+t];"
  }
  let db_init = if lowering.double_buffer {
    (
      $| lf_weight_slot<M> slots[2];
      $| lf_fill_slot<M,STEP>(slots[0],base,lf_bank_block<K,STEP>(tile,0));
    )
  } else {
    ""
  }
  let db_step = if lowering.double_buffer {
    (
      $|  if(k+1<K/32)lf_fill_slot<M,STEP>(slots[(k+1)&1],base,lf_bank_block<K,STEP>(tile,k+1));
      $|  auto& slot=slots[k&1];
    )
  } else {
    (
      $|  lf_weight_slot<M> slot;
      $|  lf_fill_slot<M,STEP>(slot,base,lf_bank_block<K,STEP>(tile,k));
    )
  }
  let narrow_section = if lowering.gate_transpose || lowering.down_pairs {
    (
      $|template<int M> struct lf_weight_slot { uint4 bits[M],factors[M]; };
      $|template<int M,int STEP>
      $|__device__ __forceinline__ void lf_fill_slot(lf_weight_slot<M>& dst,const unsigned char* base,unsigned long long block){
      $| unsigned lane=threadIdx.x%32;
      $| #pragma unroll
      $| for(int m=0;m<M;m++){
      $|  const uint4* record=lf_record<M,STEP>(base,block,m);
      $|\{load_bits}
      $|\{narrow_factors}
      $| }
      $|}
      $|template<int M,int K,int STEP>
      $|__device__ __forceinline__ void lf_narrow_dot(const __nv_bfloat16* x,const unsigned char* base,
      $| int job,int tile,float (&d)[M][4][2]){
      $| const unsigned g=threadIdx.x%32/4,t=threadIdx.x%4;
      $| const unsigned* a=(const unsigned*)(x+(unsigned long long)(job<0?0:job)*K);
      $| const unsigned pick=(g&1)?0x31:0x20;
      $|\{db_init}
      $| #pragma unroll 2
      $| for(int k=0;k<K/32;k++){
      $|\{db_step}
      $|  auto& bits=slot.bits;
      $|  auto& factors=slot.factors;
      $|  #pragma unroll
      $|  for(int h=0;h<2;h++){
      $|   int r=16*k+8*h+t;
      $|   unsigned lo=job<0?0:a[r],hi=job<0?0:a[r+4];
      $|   #pragma unroll
      $|   for(int m=0;m<M;m++){
      $|    #pragma unroll
      $|    for(int j=0;j<4;j+=2){
      $|     unsigned even=((unsigned*)&bits[m])[j],odd=((unsigned*)&bits[m])[j+1];
      $|     unsigned b0=h?lf_decode_pair<1>(even):lf_decode_pair<0>(even);
      $|     unsigned b1=h?lf_decode_pair<1>(odd):lf_decode_pair<0>(odd);
      $|     unsigned b2=h?lf_decode_pair<3>(even):lf_decode_pair<2>(even);
      $|     unsigned b3=h?lf_decode_pair<3>(odd):lf_decode_pair<2>(odd);
      $|     float p[4];
      $|     asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%10,%10,%10};"
      $|      : "=f"(p[0]),"=f"(p[1]),"=f"(p[2]),"=f"(p[3]) : "r"(b0),"r"(b1),"r"(b2),"r"(b3),"r"(lo),"r"(hi),"f"(0.f));
      $|     __nv_fp8x2_e4m3 sf;
      $|\{narrow_sf}
      $|     float2 scale=(float2)sf;
      $|     #pragma unroll
      $|     for(int i=0;i<2;i++){
      $|      d[m][j][i]=fmaf(p[i],scale.x,d[m][j][i]);
      $|      d[m][j+1][i]=fmaf(p[i+2],scale.y,d[m][j+1][i]);
      $|     }
      $|    }
      $|   }
      $|  }
      $| }
      $|}
    )
  } else {
    ""
  }
  (
    $|#ifndef LF_PACKED_B16_K32
    $|#define LF_PACKED_B16_K32
    $|#include <cuda_bf16.h>
    $|#include <cuda_fp8.h>
    $|__device__ __forceinline__ unsigned lf_unpack_pair(unsigned p){
    $| unsigned x=((p&0x70007u)<<6)|((p&0x80008u)<<12),out;
    $| asm("mul.rn.bf16x2 %0,%1,%2;" : "=r"(out) : "r"(x),"r"(0x7e807e80u));
    $| return out;
    $|}
    $|template<int J>
    $|__device__ __forceinline__ unsigned lf_decode_pair(unsigned v){
    $|\{decode_body}
    $|}
    $|\{resident_decl}
    $|\{stream_helper}
    $|template<int K,int STEP>
    $|__device__ __forceinline__ unsigned long long lf_bank_block(int tile,int k){
    $|\{bank_block_body}
    $|}
    $|template<int M,int STEP>
    $|__device__ __forceinline__ const uint4* lf_record(const unsigned char* base,unsigned long long block,int m){
    $|\{record_body}
    $|}
    $|\{narrow_section}
    $|template<int M,int K,int STEP,bool LOW_ONLY=false>
    $|__device__ __forceinline__ void lf_tile_dot(const __nv_bfloat16* x,const unsigned char* base,
    $|  int ja,int jb,int tile,float (&d)[M][4][4]){
    $| const int lane=threadIdx.x%32,t=lane%4;
    $| const unsigned* a=(const unsigned*)(x+(unsigned long long)(ja<0?0:ja)*K);
    $| const unsigned* b=(const unsigned*)(x+(unsigned long long)(jb<0?0:jb)*K);
    $| #pragma unroll 2
    $| for(int k=0;k<K/32;k++){
    $|  unsigned long long block=lf_bank_block<K,STEP>(tile,k);
    $|  uint4 v[M],s[M];
    $|  #pragma unroll
    $|  for(int m=0;m<M;m++){
    $|   const uint4* record=lf_record<M,STEP>(base,block,m);
    $|\{load_tile_bits}
    $|\{tile_scales}
    $|  }
    $|  #pragma unroll
    $|  for(int h=0;h<2;h++){
    $|   int r=k*16+h*8+t;
    $|   uint2 u=ja<0?make_uint2(0,0):make_uint2(a[r],a[r+4]),z=LOW_ONLY||jb<0?make_uint2(0,0):make_uint2(b[r],b[r+4]);
    $|   #pragma unroll
    $|   for(int m=0;m<M;m++){
    $|    #pragma unroll
    $|    for(int j=0;j<4;j++){
    $|     unsigned bits=((unsigned*)&v[m])[j];
    $|     unsigned c=h?lf_decode_pair<1>(bits):lf_decode_pair<0>(bits);
    $|     unsigned e=h?lf_decode_pair<3>(bits):lf_decode_pair<2>(bits);
    $|     unsigned short scales=((unsigned short*)&s[m])[4*h+j];
    $|     float p[4];
    $|     asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%10,%10,%10};"
    $|      : "=f"(p[0]),"=f"(p[1]),"=f"(p[2]),"=f"(p[3]) : "r"(u.x),"r"(z.x),"r"(u.y),"r"(z.y),"r"(c),"r"(e),"f"(0.f));
    $|     __nv_fp8x2_e4m3 sf;sf.__x=scales;float2 scale=(float2)sf;
    $|     #pragma unroll
    $|     for(int i=0;i<(LOW_ONLY?2:4);i++)d[m][j][i]=fmaf(p[i],(i&1)?scale.y:scale.x,d[m][j][i]);
    $|    }
    $|   }
    $|  }
    $| }
    $|}
    $|#endif
  )
}
