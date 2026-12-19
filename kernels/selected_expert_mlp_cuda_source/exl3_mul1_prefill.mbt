///|
/// Pure MoonBit AOT CUDA generator for wide-batch (`M = 64..128` rows) EXL3
/// 1.7.1 `mul1` Tensor Core Prefill GEMM (`mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`)
/// targeting 3,000+ tok/s prefill on Blackwell GB10 (`sm_121a`).
///
/// Pipeline:
///   1. `{symbol}_wht_in`:  X_rot[M, K] = H_128(X[M, K] * su)
///   2. `{symbol}_gemm`:    Y_rot[M, N] = X_rot[M, K] * dequant_mul1(W_trellis)
///                          (fused dequant-to-SMEM + 64x64x16 BF16 Tensor Core MMA)
///   3. `{symbol}_wht_out`: Y[M, N]     = H_128(Y_rot[M, N]) * sv
pub fn exl3_mul1_prefill_gemm_source(
  symbol~ : String,
  hidden~ : Int32,
  output_dim~ : Int32,
  trellis_words_u16~ : Int32 = 80,
) -> Bytes {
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
    $|extern "C" __global__ void \{symbol}_wht_in(
    $|  const int *counts,
    $|  const __nv_bfloat16 *input,
    $|  const float *su,
    $|  __nv_bfloat16 *x_rot
    $|) {
    $|  constexpr int K = \{hidden};
    $|  const int live = counts[3];
    $|  const int row = blockIdx.y, col = blockIdx.x * 128 + threadIdx.x;
    $|  if (live < 1 || row >= live || col >= K) return;
    $|  __shared__ float scratch[128];
    $|  const float v = __bfloat162float(__ldg(input + (unsigned long long)row * K + col)) * __ldg(su + col);
    $|  const float r = \{symbol}_wht128_mix(v, scratch) * 0.08838834764831845f; // 1/sqrt(128)
    $|  x_rot[(unsigned long long)row * K + col] = __float2bfloat16_rn(r);
    $|}
    $|extern "C" __global__ void \{symbol}_wht_out(
    $|  const int *counts,
    $|  const float *y_rot,
    $|  const float *sv,
    $|  __nv_bfloat16 *output
    $|) {
    $|  constexpr int N = \{output_dim};
    $|  const int live = counts[3];
    $|  const int row = blockIdx.y, col = blockIdx.x * 128 + threadIdx.x;
    $|  if (live < 1 || row >= live || col >= N) return;
    $|  __shared__ float scratch[128];
    $|  const float v = y_rot[(unsigned long long)row * N + col];
    $|  const float r = \{symbol}_wht128_mix(v, scratch) * 0.08838834764831845f; // 1/sqrt(128)
    $|  output[(unsigned long long)row * N + col] = __float2bfloat16_rn(r * __ldg(sv + col));
    $|}
    $|extern "C" __global__ void \{symbol}_gemm(
    $|  const int *counts,
    $|  const __nv_bfloat16 *x_rot,
    $|  const uint32_t *trellis,
    $|  float *y_rot
    $|) {
    $|  constexpr int K = \{hidden}, N = \{output_dim};
    $|  constexpr int half_bits = \{half_bits}, words = \{words};
    $|  const int live = counts[3];
    $|  const int m0 = blockIdx.y * 128;
    $|  const int n0 = blockIdx.x * 64;
    $|  if (live < 1 || m0 >= live || n0 >= N) return;
    $|  const int tid = threadIdx.x; // 256 threads = 8 warps (4x2 warp grid covering 128x64)
    $|  const int warp = tid >> 5;
    $|  const int lane = tid & 31;
    $|  const int wm = (warp >> 1) * 32; // 0, 32, 64, 96
    $|  const int wn = (warp & 1) * 32;  // 0 or 32
    $|  __shared__ __nv_bfloat16 sA[128][16];
    $|  __shared__ __nv_bfloat16 sB[64][16]; // [n_local][k_local]
    $|  float c[2][4][4];
    $|  #pragma unroll
    $|  for (int mi = 0; mi < 2; ++mi)
    $|    #pragma unroll
    $|    for (int ni = 0; ni < 4; ++ni)
    $|      #pragma unroll
    $|      for (int q = 0; q < 4; ++q) c[mi][ni][q] = 0.f;
    $|  const int k_tiles = K / 16;
    $|  const int n_tiles = N / 16;
    $|  for (int kt = 0; kt < k_tiles; ++kt) {
    $|    // 1. Load sA[128][16] (2048 bf16 = 8 bf16/thread across 256 threads)
    $|    #pragma unroll
    $|    for (int idx = tid; idx < 2048; idx += 256) {
    $|      const int rm = idx >> 4, rk = idx & 15;
    $|      const int gm = m0 + rm;
    $|      sA[rm][rk] = (gm < live) ? __ldg(x_rot + (unsigned long long)gm * K + kt * 16 + rk) : __float2bfloat16_rn(0.f);
    $|    }
    $|    // 2. Dequantize 4 EXL3 16x16 tiles into sB[64][16] (1024 weights = ONLY 4/thread!)
    $|    #pragma unroll
    $|    for (int idx = tid; idx < 1024; idx += 256) {
    $|      const int rn = idx >> 4, u = idx & 15;
    $|      const int col = n0 + rn;
    $|      const uint32_t *tile = trellis + ((unsigned long long)kt * n_tiles + (col >> 4)) * words;
    $|      const int p = (col & 7) * 32 + ((u & 6) << 2) + ((col & 8) >> 1) + ((u & 8) >> 2) + (u & 1);
    $|      const int end = ((p + 1) * half_bits) >> 1;
    $|      const int bit = (end + words * 32 - 16) % (words * 32);
    $|      const int i = bit >> 5, shift = bit & 31;
    $|      const uint32_t first = __ldg(tile + i);
    $|      const uint32_t next = __ldg(tile + ((i + 1 == words) ? 0 : i + 1));
    $|      const uint32_t st = __funnelshift_l(next, first, shift) >> 16;
    $|      sB[rn][u] = __float2bfloat16_rn(\{symbol}_mul1_code(st));
    $|    }
    $|    __syncthreads();
    $|    // 3. Tensor Core mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32
    $|    const int g = lane >> 2, t = lane & 3;
    $|    uint32_t a_frag[2][4];
    $|    #pragma unroll
    $|    for (int mi = 0; mi < 2; ++mi) {
    $|      const int r0 = wm + mi * 16 + g;
    $|      const int r1 = r0 + 8;
    $|      const uint32_t *pa0 = (const uint32_t *)&sA[r0][t * 2];
    $|      const uint32_t *pa1 = (const uint32_t *)&sA[r1][t * 2];
    $|      const uint32_t *pa2 = (const uint32_t *)&sA[r0][t * 2 + 8];
    $|      const uint32_t *pa3 = (const uint32_t *)&sA[r1][t * 2 + 8];
    $|      a_frag[mi][0] = *pa0; a_frag[mi][1] = *pa1; a_frag[mi][2] = *pa2; a_frag[mi][3] = *pa3;
    $|    }
    $|    #pragma unroll
    $|    for (int ni = 0; ni < 4; ++ni) {
    $|      const int rn = wn + ni * 8 + g;
    $|      const uint32_t b0 = *(const uint32_t *)&sB[rn][t * 2];
    $|      const uint32_t b1 = *(const uint32_t *)&sB[rn][t * 2 + 8];
    $|      #pragma unroll
    $|      for (int mi = 0; mi < 2; ++mi) {
    $|        asm volatile(
    $|          "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
    $|          "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
    $|          : "+f"(c[mi][ni][0]), "+f"(c[mi][ni][1]), "+f"(c[mi][ni][2]), "+f"(c[mi][ni][3])
    $|          : "r"(a_frag[mi][0]), "r"(a_frag[mi][1]), "r"(a_frag[mi][2]), "r"(a_frag[mi][3]),
    $|            "r"(b0), "r"(b1)
    $|        );
    $|      }
    $|    }
    $|    __syncthreads();
    $|  }
    $|  const int g = lane >> 2, t = lane & 3;
    $|  #pragma unroll
    $|  for (int mi = 0; mi < 2; ++mi) {
    $|    const int r0 = m0 + wm + mi * 16 + g;
    $|    const int r1 = r0 + 8;
    $|    #pragma unroll
    $|    for (int ni = 0; ni < 4; ++ni) {
    $|      const int c0 = n0 + wn + ni * 8 + t * 2;
    $|      if (r0 < live) {
    $|        y_rot[(unsigned long long)r0 * N + c0] = c[mi][ni][0];
    $|        y_rot[(unsigned long long)r0 * N + c0 + 1] = c[mi][ni][1];
    $|      }
    $|      if (r1 < live) {
    $|        y_rot[(unsigned long long)r1 * N + c0] = c[mi][ni][2];
    $|        y_rot[(unsigned long long)r1 * N + c0 + 1] = c[mi][ni][3];
    $|      }
    $|    }
    $|  }
    $|}
    $|extern "C" __global__ void \{symbol}_dequant_bf16(
    $|  const uint32_t *trellis,
    $|  __nv_bfloat16 *w_bf16_kn
    $|) {
    $|  constexpr int K = \{hidden}, N = \{output_dim};
    $|  constexpr int half_bits = \{half_bits}, words = \{words};
    $|  const int n_tiles = N / 16;
    $|  const int kt = blockIdx.y;
    $|  const int nt = blockIdx.x;
    $|  if (kt >= K / 16 || nt >= n_tiles) return;
    $|  const int tid = threadIdx.x;
    $|  const int u = tid >> 4;
    $|  const int col_local = tid & 15;
    $|  const int col = nt * 16 + col_local;
    $|  const uint32_t *tile = trellis + ((unsigned long long)kt * n_tiles + nt) * words;
    $|  const int p = (col & 7) * 32 + ((u & 6) << 2) + ((col & 8) >> 1) + ((u & 8) >> 2) + (u & 1);
    $|  const int end = ((p + 1) * half_bits) >> 1;
    $|  const int bit = (end + words * 32 - 16) % (words * 32);
    $|  const int i = bit >> 5, shift = bit & 31;
    $|  const uint32_t first = __ldg(tile + i);
    $|  const uint32_t next = __ldg(tile + ((i + 1 == words) ? 0 : i + 1));
    $|  const uint32_t st = __funnelshift_l(next, first, shift) >> 16;
    $|  w_bf16_kn[(unsigned long long)(kt * 16 + u) * N + col] = __float2bfloat16_rn(\{symbol}_mul1_code(st));
    $|}
  @utf8.encode(text)
}
