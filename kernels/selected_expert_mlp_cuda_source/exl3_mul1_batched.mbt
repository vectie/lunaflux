///|
/// Pure MoonBit AOT CUDA generators for high-bandwidth batched MoE and Split-K
/// dense EXL3 1.7.1 `mul1` kernels tuned to saturate all 48 SMs of GB10 (`sm_121a`):
/// - Cooperative 16-thread shared-memory `tile` staging.
/// - Split-K + `w1`/`w3` parallel MoE gate/up (`grid = (N/128, live*top_k*SK, 2)`
///   = 216+ CTAs, half register/SMEM pressure) + fused SwiGLU epilogue.
/// - Batched 6-expert `w2` down projection + deterministic weighted combine.
/// - `template <int LIVE>` Split-K dense EXL3 GEMV (`wq_a`, `wkv`, `wob`,
///   `shared_up`, `shared_down`) and batched 4-slice `wo_a`.

///|
pub fn exl3_mul1_moe_gate_up_swiglu_source(
  symbol~ : String,
  hidden~ : Int32,
  intermediate_per_rank~ : Int32,
  top_k~ : Int32 = 6,
  split_k~ : Int32 = 2,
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
    $|extern "C" __global__ void \{symbol}(
    $|  const int *counts,
    $|  const __nv_bfloat16 *input,
    $|  const int *expert_ids,
    $|  const uint32_t *w1_trellis_bank,
    $|  const float *w1_su_bank,
    $|  const uint32_t *w3_trellis_bank,
    $|  const float *w3_su_bank,
    $|  float *partial_gu
    $|) {
    $|  constexpr int K = \{hidden}, N = \{intermediate_per_rank}, TOPK = \{top_k}, SK = \{split_k};
    $|  constexpr int half_bits = \{half_bits}, words = \{words};
    $|  constexpr unsigned long long expert_trellis_stride = (unsigned long long)(K / 16) * (N / 16) * words;
    $|  const int live = counts[3];
    $|  const int job = blockIdx.y / SK;
    $|  const int sk = blockIdx.y % SK;
    $|  const int branch = blockIdx.z; // 0 = w1 (gate), 1 = w3 (up)
    $|  if (live < 1 || job >= live * TOPK || branch > 1 || blockDim.x != 128 || blockIdx.x >= N / 128) return;
    $|  const int r = job / TOPK;
    $|  const int slot = job % TOPK;
    $|  const int eid = expert_ids[r * TOPK + slot];
    $|  if (eid < 0) return;
    $|  const int tid = threadIdx.x, col = blockIdx.x * 128 + tid;
    $|  const uint32_t *tr = (branch == 0 ? w1_trellis_bank : w3_trellis_bank) + (unsigned long long)eid * expert_trellis_stride;
    $|  const float *su = (branch == 0 ? w1_su_bank : w3_su_bank) + (unsigned long long)eid * K;
    $|  const int k_blocks = K / 128;
    $|  const int kb_begin = (k_blocks * sk) / SK;
    $|  const int kb_end = (k_blocks * (sk + 1)) / SK;
    $|  __shared__ float scratch[128];
    $|  __shared__ float x_rot[128];
    $|  float acc = 0.f;
    $|  for (int kbi = kb_begin; kbi < kb_end; ++kbi) {
    $|    const int kb = kbi * 128;
    $|    const float xin = __bfloat162float(__ldg(input + (unsigned long long)r * K + kb + tid)) * __ldg(su + kb + tid);
    $|    x_rot[tid] = \{symbol}_wht128_mix(xin, scratch);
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
    $|        const uint32_t st = __funnelshift_l(next, first, shift) >> 16;
    $|        acc = fmaf(x_rot[t * 16 + u], \{symbol}_mul1_code(st), acc);
    $|      }
    $|    }
    $|    __syncthreads();
    $|  }
    $|  partial_gu[((unsigned long long)(job * 2 + branch) * SK + sk) * N + col] = acc;
    $|}
    $|extern "C" __global__ void \{symbol}_swiglu(
    $|  const int *counts,
    $|  const int *expert_ids,
    $|  const float *partial_gu,
    $|  const float *w1_sv_bank,
    $|  const float *w3_sv_bank,
    $|  __nv_bfloat16 *act_out
    $|) {
    $|  constexpr int N = \{intermediate_per_rank}, TOPK = \{top_k}, SK = \{split_k};
    $|  const int live = counts[3];
    $|  const int job = blockIdx.y;
    $|  if (live < 1 || job >= live * TOPK || blockDim.x != 128 || blockIdx.x >= N / 128) return;
    $|  const int r = job / TOPK, slot = job % TOPK;
    $|  const int eid = expert_ids[r * TOPK + slot];
    $|  if (eid < 0) return;
    $|  const int tid = threadIdx.x, col = blockIdx.x * 128 + tid;
    $|  __shared__ float scratch[128];
    $|  float s_gate = 0.f, s_up = 0.f;
    $|  #pragma unroll
    $|  for (int sk = 0; sk < SK; ++sk) {
    $|    s_gate += partial_gu[((unsigned long long)(job * 2 + 0) * SK + sk) * N + col];
    $|    s_up += partial_gu[((unsigned long long)(job * 2 + 1) * SK + sk) * N + col];
    $|  }
    $|  const float gate = \{symbol}_wht128_mix(s_gate, scratch) * (1.f / 128.f) * __ldg(w1_sv_bank + (unsigned long long)eid * N + col);
    $|  const float up = \{symbol}_wht128_mix(s_up, scratch) * (1.f / 128.f) * __ldg(w3_sv_bank + (unsigned long long)eid * N + col);
    $|  const float g_clamped = fminf(gate, 10.0f);
    $|  const float u_clamped = fmaxf(-10.0f, fminf(up, 10.0f));
    $|  const float silu = g_clamped / (1.0f + __expf(-g_clamped));
    $|  act_out[(unsigned long long)job * N + col] = __float2bfloat16_rn(silu * u_clamped);
    $|}
  @utf8.encode(text)
}

///|
pub fn exl3_mul1_moe_down_source(
  symbol~ : String,
  intermediate_per_rank~ : Int32,
  hidden~ : Int32,
  top_k~ : Int32 = 6,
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
    $|extern "C" __global__ void \{symbol}(
    $|  const int *counts,
    $|  const __nv_bfloat16 *act_in,
    $|  const int *expert_ids,
    $|  const float *expert_weights,
    $|  const uint32_t *w2_trellis_bank,
    $|  const float *w2_su_bank,
    $|  const float *w2_sv_bank,
    $|  float *partial_out
    $|) {
    $|  constexpr int K = \{intermediate_per_rank}, N = \{hidden}, TOPK = \{top_k};
    $|  constexpr int half_bits = \{half_bits}, words = \{words};
    $|  constexpr unsigned long long expert_trellis_stride = (unsigned long long)(K / 16) * (N / 16) * words;
    $|  const int live = counts[3];
    $|  const int job = blockIdx.y;
    $|  if (live < 1 || job >= live * TOPK || blockDim.x != 128 || blockIdx.x >= N / 128) return;
    $|  const int r = job / TOPK;
    $|  const int slot = job % TOPK;
    $|  const int eid = expert_ids[r * TOPK + slot];
    $|  const float ew = expert_weights[r * TOPK + slot];
    $|  const int tid = threadIdx.x, col = blockIdx.x * 128 + tid;
    $|  if (eid < 0) {
    $|    partial_out[(unsigned long long)job * N + col] = 0.f;
    $|    return;
    $|  }
    $|  const uint32_t *w2_tr = w2_trellis_bank + (unsigned long long)eid * expert_trellis_stride;
    $|  const float *w2_su = w2_su_bank + (unsigned long long)eid * K;
    $|  const float w2_sv_val = __ldg(w2_sv_bank + (unsigned long long)eid * N + col);
    $|  __shared__ float scratch[128];
    $|  __shared__ float x_w2[128];
    $|  float acc = 0.f;
    $|  for (int kb = 0; kb < K; kb += 128) {
    $|    const float xin = __bfloat162float(__ldg(act_in + (unsigned long long)job * K + kb + tid));
    $|    x_w2[tid] = \{symbol}_wht128_mix(xin * __ldg(w2_su + kb + tid), scratch);
    $|    __syncthreads();
    $|    #pragma unroll 1
    $|    for (int t = 0; t < 8; ++t) {
    $|      const uint32_t *tile = w2_tr + ((unsigned long long)(kb / 16 + t) * (N / 16) + (col >> 4)) * words;
    $|      #pragma unroll
    $|      for (int u = 0; u < 16; ++u) {
    $|        const int p = (col & 7) * 32 + ((u & 6) << 2) + ((col & 8) >> 1) + ((u & 8) >> 2) + (u & 1);
    $|        const int end = ((p + 1) * half_bits) >> 1;
    $|        const int bit = (end + words * 32 - 16) % (words * 32);
    $|        const int i = bit >> 5, shift = bit & 31;
    $|        const uint32_t first = __ldg(tile + i);
    $|        const uint32_t next = __ldg(tile + ((i + 1 == words) ? 0 : i + 1));
    $|        const uint32_t st = __funnelshift_l(next, first, shift) >> 16;
    $|        acc = fmaf(x_w2[t * 16 + u], \{symbol}_mul1_code(st), acc);
    $|      }
    $|    }
    $|    __syncthreads();
    $|  }
    $|  const float y = \{symbol}_wht128_mix(acc, scratch) * (1.f / 128.f) * w2_sv_val * ew;
    $|  partial_out[(unsigned long long)job * N + col] = y;
    $|}
    $|extern "C" __global__ void \{symbol}_reduce(
    $|  const int *counts,
    $|  const float *partial_out,
    $|  const __nv_bfloat16 *shared_out,
    $|  __nv_bfloat16 *combined_out
    $|) {
    $|  constexpr int N = \{hidden}, TOPK = \{top_k};
    $|  const int live = counts[3];
    $|  const int col = blockIdx.x * blockDim.x + threadIdx.x;
    $|  const int r = blockIdx.y;
    $|  if (live < 1 || r >= live || col >= N) return;
    $|  float sum = __bfloat162float(shared_out[(unsigned long long)r * N + col]);
    $|  #pragma unroll
    $|  for (int slot = 0; slot < TOPK; ++slot) {
    $|    sum += partial_out[(unsigned long long)(r * TOPK + slot) * N + col];
    $|  }
    $|  combined_out[(unsigned long long)r * N + col] = __float2bfloat16_rn(sum);
    $|}
  @utf8.encode(text)
}

///|
/// `template <int LIVE>` Split-K EXL3 `mul1` GEMV (`grid = (N/128, split_k, slices)`)
/// saturating all 48 SMs of GB10 even for narrow dense projections (`wq_a`, `wkv`,
/// `wo_a` 4-slice batched, `wob`, `shared_up`, `shared_down`).
pub fn exl3_mul1_splitk_gemv_source(
  symbol~ : String,
  rows~ : Int32,
  hidden~ : Int32,
  output_dim~ : Int32,
  split_k~ : Int32 = 4,
  slices~ : Int32 = 1,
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
    $|template <int LIVE>
    $|static __device__ __forceinline__ void \{symbol}_splitk_run(
    $|  const __nv_bfloat16 *input,
    $|  const uint32_t *trellis,
    $|  const float *su,
    $|  float *partial_accum,
    $|  int sk,
    $|  int sl,
    $|  float *scratch,
    $|  float (*tile_x)[128]
    $|) {
    $|  constexpr int K = \{hidden}, N = \{output_dim}, SK = \{split_k}, SLICES = \{slices};
    $|  constexpr int half_bits = \{half_bits}, words = \{words};
    $|  constexpr unsigned long long slice_tr_stride = (unsigned long long)(K / 16) * (N / 16) * words;
    $|  const int tid = threadIdx.x, col = blockIdx.x * 128 + tid;
    $|  const uint32_t *tr = trellis + (unsigned long long)sl * slice_tr_stride;
    $|  const float *su_s = su + (unsigned long long)sl * K;
    $|  const int k_blocks = K / 128;
    $|  const int kb_begin = (k_blocks * sk) / SK;
    $|  const int kb_end = (k_blocks * (sk + 1)) / SK;
    $|  float accum[LIVE];
    $|  #pragma unroll
    $|  for (int r = 0; r < LIVE; ++r) accum[r] = 0.f;
    $|  for (int kbi = kb_begin; kbi < kb_end; ++kbi) {
    $|    const int kb = kbi * 128;
    $|    const float su_val = __ldg(su_s + kb + tid);
    $|    #pragma unroll
    $|    for (int r = 0; r < LIVE; ++r) {
    $|      const float in = __bfloat162float(__ldg(input + (unsigned long long)(r * SLICES + sl) * K + kb + tid)) * su_val;
    $|      tile_x[r][tid] = \{symbol}_wht128_mix(in, scratch);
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
    $|        const uint32_t st = __funnelshift_l(next, first, shift) >> 16;
    $|        const float w_val = \{symbol}_mul1_code(st);
    $|        const int x_idx = t * 16 + u;
    $|        #pragma unroll
    $|        for (int r = 0; r < LIVE; ++r) {
    $|          accum[r] = fmaf(tile_x[r][x_idx], w_val, accum[r]);
    $|        }
    $|      }
    $|    }
    $|    __syncthreads();
    $|  }
    $|  #pragma unroll
    $|  for (int r = 0; r < LIVE; ++r) {
    $|    partial_accum[(((unsigned long long)sl * LIVE + r) * SK + sk) * N + col] = accum[r];
    $|  }
    $|}
    $|extern "C" __global__ void \{symbol}_splitk(
    $|  const int *counts,
    $|  const __nv_bfloat16 *input,
    $|  const uint32_t *trellis,
    $|  const float *su,
    $|  float *partial_accum
    $|) {
    $|  constexpr int N = \{output_dim}, SK = \{split_k}, SLICES = \{slices};
    $|  const int live = counts[3];
    $|  const int sk = blockIdx.y;
    $|  const int sl = blockIdx.z;
    $|  if (live < 1 || live > \{rows} || sk >= SK || sl >= SLICES || blockDim.x != 128 || blockIdx.x >= N / 128) return;
    $|  __shared__ float scratch[128];
    $|  __shared__ float tile_x[6][128];
    $|  if (live == 1) {
    $|    \{symbol}_splitk_run<1>(input, trellis, su, partial_accum, sk, sl, scratch, tile_x);
    $|  } else if (live == 2) {
    $|    \{symbol}_splitk_run<2>(input, trellis, su, partial_accum, sk, sl, scratch, tile_x);
    $|  } else if (live == 3) {
    $|    \{symbol}_splitk_run<3>(input, trellis, su, partial_accum, sk, sl, scratch, tile_x);
    $|  } else if (live == 4) {
    $|    \{symbol}_splitk_run<4>(input, trellis, su, partial_accum, sk, sl, scratch, tile_x);
    $|  } else if (live == 5) {
    $|    \{symbol}_splitk_run<5>(input, trellis, su, partial_accum, sk, sl, scratch, tile_x);
    $|  } else {
    $|    \{symbol}_splitk_run<6>(input, trellis, su, partial_accum, sk, sl, scratch, tile_x);
    $|  }
    $|}
    $|extern "C" __global__ void \{symbol}_epilogue(
    $|  const int *counts,
    $|  const float *partial_accum,
    $|  const float *sv,
    $|  __nv_bfloat16 *output
    $|) {
    $|  constexpr int N = \{output_dim}, SK = \{split_k}, SLICES = \{slices};
    $|  const int live = counts[3];
    $|  const int sl = blockIdx.y;
    $|  if (live < 1 || live > \{rows} || sl >= SLICES || blockDim.x != 128 || blockIdx.x >= N / 128) return;
    $|  const int tid = threadIdx.x, col = blockIdx.x * 128 + tid;
    $|  const float sv_val = __ldg(sv + (unsigned long long)sl * N + col);
    $|  __shared__ float scratch[128];
    $|  for (int r = 0; r < live; ++r) {
    $|    float sum = 0.f;
    $|    #pragma unroll
    $|    for (int sk = 0; sk < SK; ++sk) {
    $|      sum += partial_accum[(((unsigned long long)sl * live + r) * SK + sk) * N + col];
    $|    }
    $|    const float y = \{symbol}_wht128_mix(sum, scratch) * (1.f / 128.f);
    $|    output[(unsigned long long)(r * SLICES + sl) * N + col] = __float2bfloat16_rn(y * sv_val);
    $|  }
    $|}
  @utf8.encode(text)
}
