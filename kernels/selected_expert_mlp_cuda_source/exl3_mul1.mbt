///|
/// Pure MoonBit AOT CUDA generator for EXL3 1.7.1 `mul1` trellis-quantized
/// expert & dense narrow GEMV (`live = 1..6`, supporting C=1..4 concurrency
/// AND DSpark/Copy-First `block_size=5` + seed verification in one pass).
///
/// Implements the exact ExLlamaV3 `mul1` transform fused in one launch:
///   y = sv * H_128( W_trellis * H_128(su * x) )
/// with `dp4a.u32.u32` + `fmaf` codebook decode, `template <int LIVE>`
/// specialization (`1..6`), and optional single-pass multi-warp `k_groups`
/// (`blockDim = (128, k_groups, 1)`) so narrow-N matrices saturate GB10 SMs
/// without a 2nd Split-K epilogue launch or partial DRAM round-trip.
pub fn exl3_mul1_gemv_source(
  symbol~ : String,
  rows~ : Int32,
  hidden~ : Int32,
  output_dim~ : Int32,
  trellis_words_u16~ : Int32 = 48,
  packed_scales~ : Bool = false,
  k_groups~ : Int32 = 1,
  slices~ : Int32 = 1,
) -> Bytes {
  let scale_type = if packed_scales { "__half" } else { "float" }
  let half_bits = trellis_words_u16 / 8
  let words = trellis_words_u16 / 2
  let text =
    $|#include <cuda_bf16.h>
    $|#include <cuda_fp16.h>
    $|#include <stdint.h>
    $|static __device__ __forceinline__ float \{symbol}_mul1_code(uint32_t state) {
    $|  const uint32_t z = state * 0x83DCD12Du;
    $|  uint32_t h;
    $|  asm("dp4a.u32.u32 %0, %1, 0x01010101, 1024;" : "=r"(h) : "r"(z));
    $|  return fmaf((float)h, 0.00676727294921875f, -10.3828125f);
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
    $|  const \{scale_type} *su,
    $|  const \{scale_type} *sv,
    $|  __nv_bfloat16 *output,
    $|  float (*scratch)[128],
    $|  float (*tile_x)[6][128]
    $|) {
    $|  constexpr int K = \{hidden}, N = \{output_dim}, KG = \{k_groups}, SLICES = \{slices};
    $|  constexpr int half_bits = \{half_bits}, words = \{words};
    $|  constexpr unsigned long long slice_tr_stride = (unsigned long long)(K / 16) * (N / 16) * words;
    $|  const int tid = threadIdx.x, ky = threadIdx.y, sl = blockIdx.y;
    $|  const int col = blockIdx.x * 128 + tid;
    $|  const uint32_t *tr = trellis + (unsigned long long)sl * slice_tr_stride;
    $|  const \{scale_type} *su_s = su + (unsigned long long)sl * K;
    $|  const int k_blocks = K / 128;
    $|  const int kb_begin = (k_blocks * ky) / KG;
    $|  const int kb_end = (k_blocks * (ky + 1)) / KG;
    $|  float accum[LIVE];
    $|  #pragma unroll
    $|  for (int r = 0; r < LIVE; ++r) accum[r] = 0.f;
    $|  for (int kbi = kb_begin; kbi < kb_end; ++kbi) {
    $|    const int kb = kbi * 128;
    $|    const float su_val = __ldg(su_s + kb + tid);
    $|    #pragma unroll
    $|    for (int r = 0; r < LIVE; ++r) {
    $|      const float in = __bfloat162float(__ldg(input + (unsigned long long)(r * SLICES + sl) * K + kb + tid)) * su_val;
    $|      tile_x[ky][r][tid] = \{symbol}_wht128_mix(in, scratch[ky]);
    $|    }
    $|    __syncthreads();
    $|    #pragma unroll 1
    $|    for (int t = 0; t < 8; ++t) {
    $|      const uint32_t *tile = tr + ((unsigned long long)(kb / 16 + t) * (N / 16) + (col >> 4)) * words;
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
    $|          accum[r] = fmaf(tile_x[ky][r][x_idx], w, accum[r]);
    $|        }
    $|      }
    $|    }
    $|    __syncthreads();
    $|  }
    $|  if (KG > 1) {
    $|    #pragma unroll
    $|    for (int r = 0; r < LIVE; ++r) tile_x[ky][r][tid] = accum[r];
    $|    __syncthreads();
    $|    if (ky == 0) {
    $|      #pragma unroll
    $|      for (int r = 0; r < LIVE; ++r) {
    $|        float sum = tile_x[0][r][tid];
    $|        #pragma unroll
    $|        for (int g = 1; g < KG; ++g) sum += tile_x[g][r][tid];
    $|        tile_x[0][r][tid] = sum;
    $|      }
    $|    }
    $|    __syncthreads();
    $|    const float sv_val = __ldg(sv + (unsigned long long)sl * N + col);
    $|    #pragma unroll
    $|    for (int r = 0; r < LIVE; ++r) {
    $|      const float v = (ky == 0) ? tile_x[0][r][tid] : 0.f;
    $|      const float y = \{symbol}_wht128_mix(v, scratch[ky]) * (1.f / 128.f);
    $|      if (ky == 0) {
    $|        output[(unsigned long long)(r * SLICES + sl) * N + col] = __float2bfloat16_rn(y * sv_val);
    $|      }
    $|    }
    $|  } else {
    $|    const float sv_val = __ldg(sv + (unsigned long long)sl * N + col);
    $|    #pragma unroll
    $|    for (int r = 0; r < LIVE; ++r) {
    $|      const float y = \{symbol}_wht128_mix(accum[r], scratch[0]) * (1.f / 128.f);
    $|      output[(unsigned long long)(r * SLICES + sl) * N + col] = __float2bfloat16_rn(y * sv_val);
    $|    }
    $|  }
    $|}
    $|extern "C" __global__ void \{symbol}(
    $|  const int *counts,
    $|  const __nv_bfloat16 *input,
    $|  const uint32_t *trellis,
    $|  const \{scale_type} *su,
    $|  const \{scale_type} *sv,
    $|  __nv_bfloat16 *output
    $|) {
    $|  constexpr int N = \{output_dim}, KG = \{k_groups}, SLICES = \{slices};
    $|  const int live = counts[3];
    $|  if (live < 1 || live > \{rows} || blockDim.x != 128 || blockDim.y != KG || blockIdx.x >= N / 128 || blockIdx.y >= SLICES) return;
    $|  __shared__ float scratch[KG][128];
    $|  __shared__ float tile_x[KG][6][128];
    $|  if (live == 1) {
    $|    \{symbol}_run_live<1>(input, trellis, su, sv, output, scratch, tile_x);
    $|  } else if (live == 2) {
    $|    \{symbol}_run_live<2>(input, trellis, su, sv, output, scratch, tile_x);
    $|  } else if (live == 3) {
    $|    \{symbol}_run_live<3>(input, trellis, su, sv, output, scratch, tile_x);
    $|  } else if (live == 4) {
    $|    \{symbol}_run_live<4>(input, trellis, su, sv, output, scratch, tile_x);
    $|  } else if (live == 5) {
    $|    \{symbol}_run_live<5>(input, trellis, su, sv, output, scratch, tile_x);
    $|  } else {
    $|    \{symbol}_run_live<6>(input, trellis, su, sv, output, scratch, tile_x);
    $|  }
    $|}
  @utf8.encode(text)
}
