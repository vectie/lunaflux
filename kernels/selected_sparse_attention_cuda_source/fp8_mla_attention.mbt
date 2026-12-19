///|
/// Pure MoonBit AOT CUDA generator for fused FP8 E4M3 MLA decode attention
/// (`fp8_bf16`, `1,790 B/tok`, `2.62 GiB/rank` for 1.5M shared KV tokens).
/// Dequantizes FP8 latent KV pages on-the-fly inside the warp dot-product
/// with zero intermediate BF16 unpack buffer, enabling `PARALLEL=4` streams
/// and 1M native context per stream on 2x DGX Sparks.
pub fn fp8_mla_decode_source(
  symbol~ : String,
  heads~ : Int32,
  latent_dim~ : Int32,
  rope_dim~ : Int32,
  scale_granularity~ : Int32 = 128,
  page_tokens~ : Int32 = 16,
  softmax_scale~ : String = "0.0883883476f",
) -> Bytes {
  let groups = (latent_dim + scale_granularity - 1) / scale_granularity
  let text =
    $|// LF_REGION_BEGIN dsa
    $|#include <cuda_bf16.h>
    $|#include <cuda_fp8.h>
    $|#include <math.h>
    $|#include <stdint.h>
    $|extern "C" __global__ void \{symbol}(
    $|  const int *counts,
    $|  const int *seq_lengths,
    $|  const int *page_table,
    $|  const int max_pages_per_seq,
    $|  const __nv_bfloat16 *q_latent,
    $|  const __nv_bfloat16 *q_rope,
    $|  const unsigned char *kv_fp8_pool,
    $|  const float *kv_scales_pool,
    $|  const __nv_bfloat16 *k_rope_pool,
    $|  __nv_bfloat16 *out_latent
    $|) {
    $|  const int seq = blockIdx.x, head = blockIdx.y, lane = threadIdx.x;
    $|  const int live = counts[3];
    $|  if (live <= 0 || seq >= live || head >= \{heads}) return;
    $|  const int len = seq_lengths[seq];
    $|  if (len <= 0) return;
    $|  __shared__ float q_buf[\{latent_dim}];
    $|  __shared__ float qr_buf[\{rope_dim}];
    $|  __shared__ float acc_buf[\{latent_dim}];
    $|  const unsigned long long q_base = ((unsigned long long)seq * \{heads}ULL + head) * \{latent_dim}ULL;
    $|  const unsigned long long qr_base = ((unsigned long long)seq * \{heads}ULL + head) * \{rope_dim}ULL;
    $|  for (int d = lane; d < \{latent_dim}; d += blockDim.x) {
    $|    q_buf[d] = __bfloat162float(q_latent[q_base + d]);
    $|    acc_buf[d] = 0.0f;
    $|  }
    $|  for (int d = lane; d < \{rope_dim}; d += blockDim.x) {
    $|    qr_buf[d] = __bfloat162float(q_rope[qr_base + d]);
    $|  }
    $|  __syncthreads();
    $|  float running_max = -1.0e30f;
    $|  float running_den = 0.0f;
    $|  for (int pos = 0; pos < len; ++pos) {
    $|    const int page = page_table[seq * max_pages_per_seq + pos / \{page_tokens}];
    $|    const int slot = pos % \{page_tokens};
    $|    const unsigned long long tok_idx = (unsigned long long)page * \{page_tokens}ULL + slot;
    $|    const unsigned char *k_fp8 = kv_fp8_pool + tok_idx * \{latent_dim}ULL;
    $|    const float *k_sc = kv_scales_pool + tok_idx * \{groups}ULL;
    $|    const __nv_bfloat16 *kr = k_rope_pool + tok_idx * \{rope_dim}ULL;
    $|    float dot = 0.0f;
    $|    for (int d = lane; d < \{latent_dim}; d += blockDim.x) {
    $|      __nv_fp8_e4m3 qv; qv.__x = __ldg(k_fp8 + d);
    $|      const float sc = __ldg(k_sc + d / \{scale_granularity});
    $|      dot = __fadd_rn(dot, __fmul_rn(q_buf[d], __fmul_rn((float)qv, sc)));
    $|    }
    $|    for (int d = lane; d < \{rope_dim}; d += blockDim.x) {
    $|      dot = __fadd_rn(dot, __fmul_rn(qr_buf[d], __bfloat162float(__ldg(kr + d))));
    $|    }
    $|    #pragma unroll
    $|    for (int off = 16; off > 0; off >>= 1) {
    $|      dot = __fadd_rn(dot, __shfl_xor_sync(0xffffffffu, dot, off));
    $|    }
    $|    __shared__ float warp_dots[4];
    $|    if ((lane & 31) == 0) warp_dots[lane >> 5] = dot;
    $|    __syncthreads();
    $|    float score = 0.0f;
    $|    for (int w = 0; w < (blockDim.x + 31) / 32; ++w) score = __fadd_rn(score, warp_dots[w]);
    $|    score = __fmul_rn(score, \{softmax_scale});
    $|    const float next_max = fmaxf(running_max, score);
    $|    const float alpha = expf(__fsub_rn(running_max, next_max));
    $|    const float beta = expf(__fsub_rn(score, next_max));
    $|    running_den = __fadd_rn(__fmul_rn(running_den, alpha), beta);
    $|    running_max = next_max;
    $|    for (int d = lane; d < \{latent_dim}; d += blockDim.x) {
    $|      __nv_fp8_e4m3 qv; qv.__x = __ldg(k_fp8 + d);
    $|      const float sc = __ldg(k_sc + d / \{scale_granularity});
    $|      acc_buf[d] = __fadd_rn(__fmul_rn(acc_buf[d], alpha), __fmul_rn(beta, __fmul_rn((float)qv, sc)));
    $|    }
    $|    __syncthreads();
    $|  }
    $|  const float inv_den = running_den > 0.0f ? __fdiv_rn(1.0f, running_den) : 0.0f;
    $|  for (int d = lane; d < \{latent_dim}; d += blockDim.x) {
    $|    out_latent[q_base + d] = __float2bfloat16_rn(__fmul_rn(acc_buf[d], inv_den));
    $|  }
    $|}
    $|// LF_REGION_END
  @utf8.encode(text)
}
