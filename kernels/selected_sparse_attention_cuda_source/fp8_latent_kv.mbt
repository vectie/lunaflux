///|
/// AOT CUDA FP8 E4M3 latent KV cache pack/unpack kernels matching
/// `KvCacheContract::LatentFp8E4M3` (per-group FP32 absmax scale).
/// Halves DSA latent KV footprint (~12 GiB saved per GB10) for 256+ prefill
/// chunks and 4-8x concurrent decode slots.
pub fn fp8_latent_kv_codec_source(
  symbol_prefix~ : String,
  latent_dim~ : Int32,
  scale_granularity~ : Int32 = 128,
) -> Bytes {
  let groups = (latent_dim + scale_granularity - 1) / scale_granularity
  let text =
    $|// LF_REGION_BEGIN dsa
    $|#include <cuda_bf16.h>
    $|#include <cuda_fp8.h>
    $|#include <math.h>
    $|extern "C" __global__ void \{symbol_prefix}_kv_pack_e4m3(
    $|  const int *counts, const __nv_bfloat16 *src,
    $|  unsigned char *dst_fp8, float *dst_scales
    $|) {
    $|  const int row=blockIdx.x, grp=blockIdx.y, lane=threadIdx.x;
    $|  const int live=counts[3];
    $|  if(live<=0||row>=live||grp>=\{groups}) return;
    $|  const int base=grp*\{scale_granularity};
    $|  const int idx=base+lane;
    $|  float v=(lane<\{scale_granularity}&&idx<\{latent_dim})?__bfloat162float(src[(unsigned long long)row*\{latent_dim}ULL+idx]):0.f;
    $|  float amax=fabsf(v);
    $|  #pragma unroll
    $|  for(int off=16;off>0;off>>=1) amax=fmaxf(amax,__shfl_xor_sync(0xffffffffu,amax,off));
    $|  __shared__ float warp_max[4];
    $|  if((lane&31)==0) warp_max[lane>>5]=amax;
    $|  __syncthreads();
    $|  float gmax=warp_max[0];
    $|  #pragma unroll
    $|  for(int w=1;w<(\{scale_granularity}+31)/32;++w) gmax=fmaxf(gmax,warp_max[w]);
    $|  const float scale=fmaxf(gmax/448.0f,1.0e-12f);
    $|  const float inv=1.0f/scale;
    $|  if(lane==0) dst_scales[(unsigned long long)row*\{groups}ULL+grp]=scale;
    $|  if(lane<\{scale_granularity}&&idx<\{latent_dim}) {
    $|    __nv_fp8_e4m3 q(v*inv);
    $|    dst_fp8[(unsigned long long)row*\{latent_dim}ULL+idx]=q.__x;
    $|  }
    $|}
    $|extern "C" __global__ void \{symbol_prefix}_kv_unpack_e4m3(
    $|  const int *counts, const unsigned char *src_fp8, const float *src_scales,
    $|  __nv_bfloat16 *dst
    $|) {
    $|  const int row=blockIdx.x, grp=blockIdx.y, lane=threadIdx.x;
    $|  const int live=counts[3];
    $|  if(live<=0||row>=live||grp>=\{groups}) return;
    $|  const int idx=grp*\{scale_granularity}+lane;
    $|  if(lane<\{scale_granularity}&&idx<\{latent_dim}) {
    $|    const float scale=src_scales[(unsigned long long)row*\{groups}ULL+grp];
    $|    __nv_fp8_e4m3 q; q.__x=src_fp8[(unsigned long long)row*\{latent_dim}ULL+idx];
    $|    dst[(unsigned long long)row*\{latent_dim}ULL+idx]=__float2bfloat16_rn(float(q)*scale);
    $|  }
    $|}
    $|// LF_REGION_END
  @utf8.encode(text)
}
