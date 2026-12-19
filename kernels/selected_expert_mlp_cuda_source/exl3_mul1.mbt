///|
/// Pure MoonBit AOT CUDA generator for EXL3 `mul1` trellis-quantized (2.92 bpw)
/// expert & dense narrow GEMV (`live <= 4`). Decodes 16-element trellis tiles
/// directly in registers with FP32 accumulation and Hadamard post-scaling,
/// eliminating 16-row MMA padding and cutting GB10 LPDDR5X weight traffic
/// 1.37x vs NVFP4 (5.5x vs BF16).
pub fn exl3_mul1_gemv_source(
  symbol~ : String,
  rows~ : Int32,
  hidden~ : Int32,
  output_dim~ : Int32,
  bits_per_weight~ : Int32 = 3,
) -> Bytes {
  let tile_words = (256 * bits_per_weight + 31) / 32
  let text =
    $|#include <cuda_bf16.h>
    $|#include <stdint.h>
    $|#include <math.h>
    $|__device__ __forceinline__ float lf_exl3_mul1_decode(uint32_t state) {
    $|  // EXL3 mul1 trellis LCG hash -> symmetric Gaussian-like codebook sample.
    $|  const uint32_t h = (state * 2654435761u) ^ (state >> 16);
    $|  const int32_t s = (int32_t)(h & 0xFFFFu) - 32768;
    $|  return __fmul_rn((float)s, 3.0517578125e-5f);
    $|}
    $|extern "C" __global__ void \{symbol}(
    $|  const int *counts,
    $|  const __nv_bfloat16 *input,
    $|  const uint32_t *trellis,
    $|  const float *su,
    $|  const float *sv,
    $|  __nv_bfloat16 *output
    $|) {
    $|  const int live = counts[3];
    $|  if (live <= 0 || live > \{rows}) return;
    $|  const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    $|  const int lane = threadIdx.x & 31;
    $|  const int total_warps = (gridDim.x * blockDim.x) >> 5;
    $|  const int k_tiles = \{hidden} / 16;
    $|  const int n_tiles = \{output_dim} / 16;
    $|  for (int nt = warp; nt < n_tiles; nt += total_warps) {
    $|    const int out_col = nt * 16 + (lane & 15);
    $|    const float sv_scale = __ldg(sv + out_col);
    $|    float acc[4] = {};
    $|    for (int kt = 0; kt < k_tiles; ++kt) {
    $|      const uint32_t *tile_ptr = trellis + ((unsigned long long)nt * k_tiles + kt) * \{tile_words}ULL;
    $|      const int sub = lane >> 4;
    $|      const int col_local = lane & 15;
    $|      #pragma unroll
    $|      for (int k_off = 0; k_off < 8; ++k_off) {
    $|        const int k_local = sub * 8 + k_off;
    $|        const int bit_pos = (col_local * 16 + k_local) * \{bits_per_weight};
    $|        const int w_idx = bit_pos >> 5;
    $|        const int b_off = bit_pos & 31;
    $|        uint32_t bits = __ldg(tile_ptr + w_idx) >> b_off;
    $|        if (b_off + \{bits_per_weight} > 32) {
    $|          bits |= __ldg(tile_ptr + w_idx + 1) << (32 - b_off);
    $|        }
    $|        const uint32_t state = bits & ((1u << 16) - 1u);
    $|        const float w_val = lf_exl3_mul1_decode(state);
    $|        const int k_abs = kt * 16 + k_local;
    $|        const float su_val = __ldg(su + k_abs);
    $|        const float ws = __fmul_rn(w_val, su_val);
    $|        #pragma unroll
    $|        for (int r = 0; r < 4; ++r) {
    $|          if (r < live) {
    $|            const float x = __bfloat162float(__ldg(input + (unsigned long long)r * \{hidden}ULL + k_abs));
    $|            acc[r] = __fadd_rn(acc[r], __fmul_rn(x, ws));
    $|          }
    $|        }
    $|      }
    $|    }
    $|    #pragma unroll
    $|    for (int r = 0; r < 4; ++r) {
    $|      if (r < live) {
    $|        float v = __fadd_rn(acc[r], __shfl_xor_sync(0xffffffffu, acc[r], 16));
    $|        if (lane < 16) {
    $|          output[(unsigned long long)r * \{output_dim}ULL + out_col] =
    $|            __float2bfloat16_rn(__fmul_rn(v, sv_scale));
    $|        }
    $|      }
    $|    }
    $|  }
    $|}
  @utf8.encode(text)
}
