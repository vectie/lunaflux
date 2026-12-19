///|
/// Pure MoonBit AOT CUDA generator for EXL3 1.7.1 `mul1` trellis-quantized
/// expert & dense narrow GEMV (`live <= 4`), supporting both fractional
/// (`trellis_words_u16 = 40` -> 2.5 bpw) and integer (`48` -> 3 bpw, `64` ->
/// 4 bpw, `80` -> 5 bpw, `96` -> 6 bpw) bit rates.
///
/// Implements the exact ExLlamaV3 `mul1` transform:
///   y = svh * H_128( W_trellis * H_128(suh * x) )
/// with procedural `mul1` decode (`0x83DCD12Du` hash -> byte-sum -> f16 affine).
pub fn exl3_mul1_gemv_source(
  symbol~ : String,
  rows~ : Int32,
  hidden~ : Int32,
  output_dim~ : Int32,
  trellis_words_u16~ : Int32 = 48,
) -> Bytes {
  let text =
    $|#include <cuda_bf16.h>
    $|#include <cuda_fp16.h>
    $|#include <stdint.h>
    $|#include <math.h>
    $|static __device__ __forceinline__ float \{symbol}_mul1_decode(uint32_t state) {
    $|  const uint32_t h = (state & 0xFFFFu) * 0x83DCD12Du;
    $|  const uint32_t t = (h & 0xFFu) + ((h >> 8) & 0xFFu) + ((h >> 16) & 0xFFu) + (h >> 24);
    $|  const float a = __half2float(__ushort_as_half(0x1EEEu));
    $|  const float b = __half2float(__ushort_as_half(0xC931u));
    $|  return __half2float(__float2half_rn(__fadd_rn(__fmul_rn(a, (float)(1024u + t)), b)));
    $|}
    $|static __device__ __forceinline__ void \{symbol}_wht128_block(float *buf, int lane) {
    $|  // In-place normalized 128-point Walsh-Hadamard transform (128 threads or strided).
    $|  for (int stride = 1; stride < 128; stride <<= 1) {
    $|    __syncthreads();
    $|    if (lane < 64) {
    $|      const int blk = (lane / stride) * (stride << 1);
    $|      const int off = lane % stride;
    $|      const int i0 = blk + off;
    $|      const int i1 = i0 + stride;
    $|      const float u = buf[i0], v = buf[i1];
    $|      buf[i0] = __fadd_rn(u, v);
    $|      buf[i1] = __fsub_rn(u, v);
    $|    }
    $|  }
    $|  __syncthreads();
    $|  const float inv = 0.08838834764831845f; // rsqrt(128.0)
    $|  if (lane < 128) buf[lane] = __fmul_rn(buf[lane], inv);
    $|  __syncthreads();
    $|}
    $|extern "C" __global__ void \{symbol}_hadamard_in(
    $|  const int *counts, const __nv_bfloat16 *input, const __half *suh, float *out
    $|) {
    $|  const int live = counts[3], row = blockIdx.x, grp = blockIdx.y, lane = threadIdx.x;
    $|  if (live <= 0 || live > \{rows} || row >= live || grp >= \{hidden / 128}) return;
    $|  __shared__ float buf[128];
    $|  const int col = grp * 128 + lane;
    $|  if (lane < 128) {
    $|    buf[lane] = __fmul_rn(__bfloat162float(input[(unsigned long long)row * \{hidden}ULL + col]), __half2float(__ldg(suh + col)));
    $|  }
    $|  \{symbol}_wht128_block(buf, lane);
    $|  if (lane < 128) out[(unsigned long long)row * \{hidden}ULL + col] = buf[lane];
    $|}
    $|extern "C" __global__ void \{symbol}_hadamard_out(
    $|  const int *counts, const float *input, const __half *svh, __nv_bfloat16 *out
    $|) {
    $|  const int live = counts[3], row = blockIdx.x, grp = blockIdx.y, lane = threadIdx.x;
    $|  if (live <= 0 || live > \{rows} || row >= live || grp >= \{output_dim / 128}) return;
    $|  __shared__ float buf[128];
    $|  const int col = grp * 128 + lane;
    $|  if (lane < 128) buf[lane] = input[(unsigned long long)row * \{output_dim}ULL + col];
    $|  \{symbol}_wht128_block(buf, lane);
    $|  if (lane < 128) {
    $|    out[(unsigned long long)row * \{output_dim}ULL + col] =
    $|      __float2bfloat16_rn(__fmul_rn(buf[lane], __half2float(__ldg(svh + col))));
    $|  }
    $|}
    $|extern "C" __global__ void \{symbol}(
    $|  const int *counts,
    $|  const float *x_hadamard,
    $|  const uint16_t *trellis,
    $|  float *y_hadamard
    $|) {
    $|  const int live = counts[3];
    $|  if (live <= 0 || live > \{rows}) return;
    $|  const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    $|  const int lane = threadIdx.x & 31;
    $|  const int total_warps = (gridDim.x * blockDim.x) >> 5;
    $|  const int k_tiles = \{hidden} / 16;
    $|  const int n_tiles = \{output_dim} / 16;
    $|  const int tile_bits = \{trellis_words_u16} * 16;
    $|  for (int nt = warp; nt < n_tiles; nt += total_warps) {
    $|    const int out_col = nt * 16 + (lane & 15);
    $|    float acc[4] = {};
    $|    for (int kt = 0; kt < k_tiles; ++kt) {
    $|      // Layout matches EXL3 safetensors [K/16, N/16, trellis_words_u16]
    $|      const uint16_t *tile_ptr = trellis + ((unsigned long long)kt * n_tiles + nt) * \{trellis_words_u16}ULL;
    $|      const int sub = lane >> 4;
    $|      const int col_local = lane & 15;
    $|      #pragma unroll
    $|      for (int k_off = 0; k_off < 8; ++k_off) {
    $|        const int k_local = sub * 8 + k_off;
    $|        const int elem = k_local * 16 + col_local;
    $|        const int bit_pos = (elem * tile_bits) >> 8;
    $|        const int w_idx = bit_pos >> 4;
    $|        const int b_off = bit_pos & 15;
    $|        const uint32_t w0 = (uint32_t)__ldg(tile_ptr + w_idx);
    $|        const uint32_t w1 = (w_idx + 1 < \{trellis_words_u16}) ? (uint32_t)__ldg(tile_ptr + w_idx + 1) : (uint32_t)__ldg(tile_ptr);
    $|        const uint32_t state = ((w0 | (w1 << 16)) >> b_off) & 0xFFFFu;
    $|        const float w_val = \{symbol}_mul1_decode(state);
    $|        const int k_abs = kt * 16 + k_local;
    $|        #pragma unroll
    $|        for (int r = 0; r < 4; ++r) {
    $|          if (r < live) {
    $|            const float x = __ldg(x_hadamard + (unsigned long long)r * \{hidden}ULL + k_abs);
    $|            acc[r] = __fadd_rn(acc[r], __fmul_rn(x, w_val));
    $|          }
    $|        }
    $|      }
    $|    }
    $|    #pragma unroll
    $|    for (int r = 0; r < 4; ++r) {
    $|      if (r < live) {
    $|        float v = __fadd_rn(acc[r], __shfl_xor_sync(0xffffffffu, acc[r], 16));
    $|        if (lane < 16) {
    $|          y_hadamard[(unsigned long long)r * \{output_dim}ULL + out_col] = v;
    $|        }
    $|      }
    $|    }
    $|  }
    $|}
  @utf8.encode(text)
}
