///|
/// In-place startup transpose and narrow/MMA KDA output projection.
/// Lowered directly from @recurrent.KdaLowering with zero `#ifdef LF_*` flags.
/// Both the packer symbol and reader share the same KdaWeightLayout.
fn packed_partial(
  symbol : String,
  rows : Int32,
  inner : Int32,
  columns : Int32,
  lowering~ : @recurrent.KdaLowering = @recurrent.KdaLowering::new(),
) -> Bytes {
  let pack_sym = lowering.packer_symbol(symbol)
  let narrow_limit = lowering.narrow_max_rows()
  let fma_step = if lowering.uses_pair_fp32() {
    (
      $|            const float2 acc=__fadd2_rn(make_float2(even[r],odd[r]),__fmul2_rn(x,b));
      $|            even[r]=acc.x; odd[r]=acc.y;
    )
  } else {
    (
      $|            even[r]=__fadd_rn(even[r],__fmul_rn(x.x,b.x));
      $|            odd[r]=__fadd_rn(odd[r],__fmul_rn(x.y,b.y));
    )
  }
  fn narrow_branch(rows_exact : Int32) -> String {
    (
      $|      if(live==\{rows_exact}){
      $|        int k=0;
      $|        for(;k+64<=\{inner};k+=64){
      $|          const auto a0=input+k+logical*2;
      $|          const auto a1=a0+32;
      $|          const float2 b0=__bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(w+k*4)));
      $|          const float2 b1=__bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(w+(k+32)*4)));
      $|          #pragma unroll
      $|          for(int r=0;r<\{rows_exact};r++){
      $|            const float2 x=__bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(a0+r*\{inner})));
      $|            const float2 b=b0;
      $|\{fma_step}
      $|          }
      $|          #pragma unroll
      $|          for(int r=0;r<\{rows_exact};r++){
      $|            const float2 x=__bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(a1+r*\{inner})));
      $|            const float2 b=b1;
      $|\{fma_step}
      $|          }
      $|        }
      $|        for(;k<\{inner};k+=32){
      $|          const auto a=input+k+logical*2;
      $|          const float2 b=__bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(w+k*4)));
      $|          #pragma unroll
      $|          for(int r=0;r<\{rows_exact};r++){
      $|            const float2 x=__bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(a+r*\{inner})));
      $|\{fma_step}
      $|          }
      $|        }
      $|      } else
    )
  }
  let triple_branch = if lowering.uses_fixed_triple() && narrow_limit >= 3 {
    narrow_branch(1) + "\n" + narrow_branch(2) + "\n" + narrow_branch(3)
  } else {
    ""
  }
  let text =
    $|// LF_REGION_BEGIN kda
    $|#include <cuda_bf16.h>
    $|extern "C" __global__ void \{pack_sym}(unsigned short *w) {
    $|  __shared__ unsigned short s[4*\{inner}];
    $|  w+=(unsigned long long)blockIdx.x*4*\{inner};
    $|  for(int i=threadIdx.x;i<4*\{inner};i+=blockDim.x)s[i]=w[i];
    $|  __syncthreads();
    $|  for(int i=threadIdx.x;i<4*\{inner};i+=blockDim.x){
    $|    int col=i/32%4,k=i/128*32+(i/8%4)*2+(i/2%4)*8+(i&1);
    $|    w[i]=s[col*\{inner}+k];
    $|  }
    $|}
    $|extern "C" __global__ void \{symbol}(const int *counts,const __nv_bfloat16 *input,
    $| const __nv_bfloat16 *weight,float *output) {
    $|  const int live=counts[3],lane=threadIdx.x%32,g=lane/4,t=lane%4;
    $|  if(live<=0||live>\{rows})return;
    $|  if(live<=\{narrow_limit}){
    $|    // Adjacent half warps consume a single aligned K32 column pair.
    $|    // Keep even/odd logical lanes independent until the final +1 fold.
    $|    const int pair=lane%16,logical=(pair%4)*4+pair/4;
    $|    for(int c=blockIdx.x*8+threadIdx.x/16;c<\{columns};c+=gridDim.x*8){
    $|      const auto w=weight+(c/4)*4ULL*\{inner}+(c%4)*32+pair*2;
    $|      float even[3]={},odd[3]={};
    $|\{triple_branch}
    $|      {
    $|      #pragma unroll 4
    $|      for(int k=0;k<\{inner};k+=32){
    $|        const float2 b=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(w+k*4));
    $|        #pragma unroll
    $|        for(int r=0;r<3;r++)if(r<live){
    $|          const auto a=input+r*\{inner}+k+logical*2;
    $|          const float2 x=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(a));
    $|\{fma_step}
    $|        }
    $|      }
    $|      }
    $|      #pragma unroll
    $|      for(int r=0;r<3;r++)if(r<live){
    $|        float e=__shfl_sync(0xffffffffu,even[r],logical,16);
    $|        float o=__shfl_sync(0xffffffffu,odd[r],logical,16);
    $|        #pragma unroll
    $|        for(int i=8;i;i>>=1){
    $|          e=__fadd_rn(e,__shfl_down_sync(0xffffffffu,e,i,16));
    $|          o=__fadd_rn(o,__shfl_down_sync(0xffffffffu,o,i,16));
    $|        }
    $|        if(!pair)output[r*\{columns}ULL+c]=__fadd_rn(e,o);
    $|      }
    $|    }
    $|    return;
    $|  }
    $|  const int stripes=(live+15)/16;
    $|  for(int job=blockIdx.x*4+threadIdx.x/32;job<stripes*\{columns/8};job+=gridDim.x*4){
    $|    const int col=job/stripes*8,row=job%stripes*16+g;
    $|    const auto w=(const uint4*)(weight+(col+g/4*4)*\{inner}ULL+(lane%16)*8);
    $|    float d[4]={};
    $|    #pragma unroll 4
    $|    for(int k=0;k<\{inner};k+=32){
    $|      const uint4 b=w[k/2];
    $|      #pragma unroll
    $|      for(int h=0;h<2;h++){
    $|        unsigned a[4]={};
    $|        #pragma unroll
    $|        for(int i=0;i<2;i++)if(row+i*8<live){
    $|          const auto x=(const unsigned*)(input+(row+i*8)*\{inner}ULL+k+h*16+t*2);
    $|          a[i]=x[0];a[i+2]=x[4];
    $|        }
    $|        asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
    $|         : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3])
    $|         : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(h?b.z:b.x),"r"(h?b.w:b.y));
    $|      }
    $|    }
    $|    #pragma unroll
    $|    for(int i=0;i<4;i++)if(row+i/2*8<live)
    $|      output[(row+i/2*8)*\{columns}ULL+col+t*2+i%2]=d[i];
    $|  }
    $|}
    $|// LF_REGION_END
  @utf8.encode(text)
}
