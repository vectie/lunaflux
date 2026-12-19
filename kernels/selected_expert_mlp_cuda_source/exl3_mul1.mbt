///|
/// Pure MoonBit AOT CUDA generator for EXL3 1.7.1 `mul1` trellis-quantized
/// expert & dense narrow GEMV (`live <= 4`), supporting both fractional
/// (`trellis_words_u16 = 40` -> 2.5 bpw) and integer (`48` -> 3 bpw, `64` ->
/// 4 bpw, `80` -> 5 bpw, `96` -> 6 bpw) bit rates.
///
/// Implements the exact ExLlamaV3 `mul1` transform fused in one launch:
///   y = sv * H_128( W_trellis * H_128(su * x) )
/// with compile-time `LIVE` specialization (`1..4`) so `live == 1` has zero
/// extra register pressure and `live == 2..4` decode each weight once across
/// all active rows.
pub fn exl3_mul1_gemv_source(
  symbol~ : String,
  rows~ : Int32,
  hidden~ : Int32,
  output_dim~ : Int32,
  trellis_words_u16~ : Int32 = 48,
) -> Bytes {
  let half_bits = trellis_words_u16 / 8
  let words = trellis_words_u16 / 2
  let text =
    $|#include <cuda_bf16.h>
    $|#include <cuda_fp16.h>
    $|#include <stdint.h>
    $|static __device__ __forceinline__ float \{symbol}_mul1_code(uint32_t state) {
    $|  const uint32_t z = state * 0x83DCD12Du;
    $|  const int h = 1024 + (z & 255u) + ((z >> 8) & 255u) + ((z >> 16) & 255u) + (z >> 24);
    $|  return __half2float(__float2half_rn((h * 1774 - 2721792) * 0x1p-18f));
    $|}
    $|static __device__ __forceinline__ float \{symbol}_wht128_mix(float v, float *scratch) {
    $|  const int i = threadIdx.x;
    $|  #pragma unroll
    $|  for (int d = 1; d < 32; d *= 2) {
    $|    const float peer = __shfl_xor_sync(0xffffffffu, v, d);
    $|    v = (i & d) ? peer - v : v + peer;
    $|  }
    $|  #pragma unroll
    $|  for (int d = 32; d < 128; d *= 2) {
    $|    __syncthreads();
    $|    scratch[i] = v;
    $|    __syncthreads();
    $|    const float peer = scratch[i ^ d];
    $|    v = (i & d) ? peer - v : v + peer;
    $|  }
    $|  __syncthreads();
    $|  return v;
    $|}
    $|template <int LIVE>
    $|static __device__ __forceinline__ void \{symbol}_run_live(
    $|  const __nv_bfloat16 *input,
    $|  const uint32_t *trellis,
    $|  const float *su,
    $|  const float *sv,
    $|  __nv_bfloat16 *output,
    $|  float *scratch,
    $|  float (*tile_x)[128]
    $|) {
    $|  constexpr int K = \{hidden}, N = \{output_dim}, half_bits = \{half_bits}, words = \{words};
    $|  const int tid = threadIdx.x, col = blockIdx.x * 128 + tid;
    $|  float accum[LIVE];
    $|  #pragma unroll
    $|  for (int r = 0; r < LIVE; ++r) accum[r] = 0.f;
    $|  const float sv_val = __ldg(sv + col);
    $|  for (int kb = 0; kb < K; kb += 128) {
    $|    const float su_val = __ldg(su + kb + tid);
    $|    #pragma unroll
    $|    for (int r = 0; r < LIVE; ++r) {
    $|      const float in = __bfloat162float(__ldg(input + (unsigned long long)r * K + kb + tid)) * su_val;
    $|      tile_x[r][tid] = \{symbol}_wht128_mix(in, scratch);
    $|    }
    $|    __syncthreads();
    $|    #pragma unroll 1
    $|    for (int t = 0; t < 8; ++t) {
    $|      const uint32_t *tile = trellis + ((unsigned long long)(kb / 16 + t) * (N / 16) + col / 16) * words;
    $|      #pragma unroll
    $|      for (int u = 0; u < 16; ++u) {
    $|        const int p = (col & 7) * 32 + ((u & 6) << 2) + ((col & 8) >> 1) + ((u & 8) >> 2) + (u & 1);
    $|        const int end = ((p + 1) * half_bits) >> 1;
    $|        const int bit = (end + words * 32 - 16) % (words * 32);
    $|        const int i = bit >> 5, shift = bit & 31;
    $|        const uint32_t first = __ldg(tile + i);
    $|        const uint32_t next = __ldg(tile + ((i + 1 == words) ? 0 : i + 1));
    $|        const uint32_t state = __funnelshift_l(next, first, shift) >> 16;
    $|        const float w = \{symbol}_mul1_code(state);
    $|        const int x_idx = t * 16 + u;
    $|        #pragma unroll
    $|        for (int r = 0; r < LIVE; ++r) {
    $|          accum[r] = fmaf(tile_x[r][x_idx], w, accum[r]);
    $|        }
    $|      }
    $|    }
    $|    __syncthreads();
    $|  }
    $|  #pragma unroll
    $|  for (int r = 0; r < LIVE; ++r) {
    $|    const float y = \{symbol}_wht128_mix(accum[r], scratch) * (1.f / 128.f);
    $|    output[(unsigned long long)r * N + col] = __float2bfloat16_rn(y * sv_val);
    $|  }
    $|}
    $|extern "C" __global__ void \{symbol}(
    $|  const int *counts,
    $|  const __nv_bfloat16 *input,
    $|  const uint32_t *trellis,
    $|  const float *su,
    $|  const float *sv,
    $|  __nv_bfloat16 *output
    $|) {
    $|  constexpr int N = \{output_dim};
    $|  const int live = counts[3];
    $|  if (live < 1 || live > \{rows} || blockDim.x != 128 || blockIdx.x >= N / 128) return;
    $|  __shared__ float scratch[128];
    $|  __shared__ float tile_x[4][128];
    $|  if (live == 1) {
    $|    \{symbol}_run_live<1>(input, trellis, su, sv, output, scratch, tile_x);
    $|  } else if (live == 2) {
    $|    \{symbol}_run_live<2>(input, trellis, su, sv, output, scratch, tile_x);
    $|  } else if (live == 3) {
    $|    \{symbol}_run_live<3>(input, trellis, su, sv, output, scratch, tile_x);
    $|  } else {
    $|    \{symbol}_run_live<4>(input, trellis, su, sv, output, scratch, tile_x);
    $|  }
    $|}
  @utf8.encode(text)
}
