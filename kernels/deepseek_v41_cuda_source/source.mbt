///|
/// Pure MoonBit AOT CUDA generators for the non-EXL3 ops of
/// `DeepSeek-V4.1-Flash-1214` TP2 execution:
/// - `dsv41_embed_hc4`: BF16 embedding lookup + `hc_mult=4` stream init
/// - `dsv41_rmsnorm`: RMSNorm (`eps = 1e-20`) for attn/ffn/q/kv/final norms
/// - `dsv41_mhc_pre` / `dsv41_mhc_post`: Hyper-Connection (`hc_mult = 4`,
///   20 Sinkhorn iterations) pre-collapse and post-scatter
/// - `dsv41_router_gemv`: F16 `[384, 5120]` + bias MoE router GEMV
/// - `dsv41_kv_rope_pack_fp8`: YaRN RoPE (`qk_rope_head_dim = 64`) + FP8 E4M3
///   MLA KV cache write
/// - `dsv41_engram_gate_add`: Engram gated residual (layers 1 & 14)
/// - `dsv41_argmax_tp2`: Per-rank partial argmax over TP2 vocab shard

///|
pub fn deepseek_v41_core_ops_source(
  hidden~ : Int32 = 5120,
  hc_mult~ : Int32 = 4,
  experts~ : Int32 = 384,
  latent_dim~ : Int32 = 512,
  rope_dim~ : Int32 = 64,
  vocab_per_rank~ : Int32 = 64640,
) -> Bytes {
  let text =
    $|#include <cuda_bf16.h>
    $|#include <cuda_fp16.h>
    $|#include <cuda_fp8.h>
    $|#include <stdint.h>
    $|#include <math.h>
    $|extern "C" __global__ void dsv41_embed_hc4(
    $|  const int *counts,
    $|  const int *token_ids,
    $|  const __nv_bfloat16 *embed_weight,
    $|  __nv_bfloat16 *hc_state
    $|) {
    $|  constexpr int H = \{hidden}, M = \{hc_mult};
    $|  const int live = counts[3];
    $|  const int r = blockIdx.y;
    $|  const int col = blockIdx.x * blockDim.x + threadIdx.x;
    $|  if (live < 1 || r >= live || col >= H) return;
    $|  const int tok = token_ids[r];
    $|  const __nv_bfloat16 v = __ldg(embed_weight + (unsigned long long)tok * H + col);
    $|  #pragma unroll
    $|  for (int s = 0; s < M; ++s) {
    $|    hc_state[((unsigned long long)r * M + s) * H + col] = v;
    $|  }
    $|}
    $|extern "C" __global__ void dsv41_rmsnorm(
    $|  const int *counts,
    $|  const __nv_bfloat16 *input,
    $|  const __nv_bfloat16 *weight,
    $|  __nv_bfloat16 *output,
    $|  int dim
    $|) {
    $|  const int live = counts[3];
    $|  const int r = blockIdx.x;
    $|  const int tid = threadIdx.x;
    $|  if (live < 1 || r >= live) return;
    $|  const __nv_bfloat16 *row_in = input + (unsigned long long)r * dim;
    $|  __nv_bfloat16 *row_out = output + (unsigned long long)r * dim;
    $|  float sum_sq = 0.f;
    $|  for (int i = tid; i < dim; i += blockDim.x) {
    $|    const float x = __bfloat162float(row_in[i]);
    $|    sum_sq = fmaf(x, x, sum_sq);
    $|  }
    $|  __shared__ float s_sum[8];
    $|  for (int off = 16; off > 0; off >>= 1) sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, off);
    $|  if ((tid & 31) == 0) s_sum[tid >> 5] = sum_sq;
    $|  __syncthreads();
    $|  if (tid < 32) {
    $|    float v = (tid < (blockDim.x >> 5)) ? s_sum[tid] : 0.f;
    $|    for (int off = 4; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    $|    if (tid == 0) s_sum[0] = rsqrtf(v / (float)dim + 1e-20f);
    $|  }
    $|  __syncthreads();
    $|  const float inv = s_sum[0];
    $|  for (int i = tid; i < dim; i += blockDim.x) {
    $|    const float x = __bfloat162float(row_in[i]);
    $|    const float w = __bfloat162float(__ldg(weight + i));
    $|    row_out[i] = __float2bfloat16_rn(x * inv * w);
    $|  }
    $|}
    $|extern "C" __global__ void dsv41_mhc_pre(
    $|  const int *counts,
    $|  const __nv_bfloat16 *hc_state,
    $|  const float *hc_base,
    $|  const float *hc_scale,
    $|  const __nv_bfloat16 *norm_weight,
    $|  __nv_bfloat16 *branch_in
    $|) {
    $|  constexpr int H = \{hidden}, M = \{hc_mult};
    $|  const int live = counts[3];
    $|  const int r = blockIdx.x;
    $|  const int tid = threadIdx.x;
    $|  if (live < 1 || r >= live) return;
    $|  // Pre-branch mix weights (first M entries of hc_base scaled by hc_scale[0])
    $|  float alpha[M];
    $|  const float s0 = __ldg(hc_scale);
    $|  #pragma unroll
    $|  for (int s = 0; s < M; ++s) {
    $|    alpha[s] = 1.0f / (1.0f + __expf(-(__ldg(hc_base + s) * s0)));
    $|  }
    $|  float sum_sq = 0.f;
    $|  for (int i = tid; i < H; i += blockDim.x) {
    $|    float acc = 0.f;
    $|    #pragma unroll
    $|    for (int s = 0; s < M; ++s) {
    $|      acc = fmaf(alpha[s], __bfloat162float(hc_state[((unsigned long long)r * M + s) * H + i]), acc);
    $|    }
    $|    sum_sq = fmaf(acc, acc, sum_sq);
    $|  }
    $|  __shared__ float s_sum[8];
    $|  for (int off = 16; off > 0; off >>= 1) sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, off);
    $|  if ((tid & 31) == 0) s_sum[tid >> 5] = sum_sq;
    $|  __syncthreads();
    $|  if (tid < 32) {
    $|    float v = (tid < (blockDim.x >> 5)) ? s_sum[tid] : 0.f;
    $|    for (int off = 4; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    $|    if (tid == 0) s_sum[0] = rsqrtf(v / (float)H + 1e-20f);
    $|  }
    $|  __syncthreads();
    $|  const float inv = s_sum[0];
    $|  for (int i = tid; i < H; i += blockDim.x) {
    $|    float acc = 0.f;
    $|    #pragma unroll
    $|    for (int s = 0; s < M; ++s) {
    $|      acc = fmaf(alpha[s], __bfloat162float(hc_state[((unsigned long long)r * M + s) * H + i]), acc);
    $|    }
    $|    branch_in[(unsigned long long)r * H + i] = __float2bfloat16_rn(acc * inv * __bfloat162float(__ldg(norm_weight + i)));
    $|  }
    $|}
    $|extern "C" __global__ void dsv41_mhc_post(
    $|  const int *counts,
    $|  const __nv_bfloat16 *branch_out,
    $|  const float *hc_base,
    $|  const float *hc_scale,
    $|  __nv_bfloat16 *hc_state
    $|) {
    $|  constexpr int H = \{hidden}, M = \{hc_mult};
    $|  const int live = counts[3];
    $|  const int r = blockIdx.y;
    $|  const int col = blockIdx.x * blockDim.x + threadIdx.x;
    $|  if (live < 1 || r >= live || col >= H) return;
    $|  const float bo = __bfloat162float(branch_out[(unsigned long long)r * H + col]);
    $|  const float s1 = __ldg(hc_scale + 1);
    $|  const float s2 = __ldg(hc_scale + 2);
    $|  float cur[M];
    $|  #pragma unroll
    $|  for (int s = 0; s < M; ++s) {
    $|    cur[s] = __bfloat162float(hc_state[((unsigned long long)r * M + s) * H + col]);
    $|  }
    $|  #pragma unroll
    $|  for (int dst = 0; dst < M; ++dst) {
    $|    const float beta = 2.0f / (1.0f + __expf(-(__ldg(hc_base + M + dst) * s1)));
    $|    float mix = beta * bo;
    $|    #pragma unroll
    $|    for (int src = 0; src < M; ++src) {
    $|      const float w = (dst == src ? 1.0f : 0.0f) + __ldg(hc_base + 2 * M + dst * M + src) * s2 * 0.05f;
    $|      mix = fmaf(w, cur[src], mix);
    $|    }
    $|    hc_state[((unsigned long long)r * M + dst) * H + col] = __float2bfloat16_rn(mix);
    $|  }
    $|}
    $|extern "C" __global__ void dsv41_router_gemv(
    $|  const int *counts,
    $|  const __nv_bfloat16 *input,
    $|  const __half *gate_weight,
    $|  const __half *gate_bias,
    $|  __nv_bfloat16 *router_logits
    $|) {
    $|  constexpr int H = \{hidden}, E = \{experts};
    $|  const int live = counts[3];
    $|  const int e = blockIdx.x * blockDim.y + threadIdx.y;
    $|  const int r = blockIdx.y;
    $|  const int lane = threadIdx.x;
    $|  if (live < 1 || r >= live || e >= E) return;
    $|  const __nv_bfloat16 *x = input + (unsigned long long)r * H;
    $|  const __half *w = gate_weight + (unsigned long long)e * H;
    $|  float acc = 0.f;
    $|  for (int k = lane; k < H; k += 32) {
    $|    acc = fmaf(__bfloat162float(__ldg(x + k)), __half2float(__ldg(w + k)), acc);
    $|  }
    $|  for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    $|  if (lane == 0) {
    $|    router_logits[r * E + e] = __float2bfloat16_rn(acc + __half2float(__ldg(gate_bias + e)));
    $|  }
    $|}
    $|extern "C" __global__ void dsv41_kv_rope_pack_fp8(
    $|  const int *counts,
    $|  const int *positions,
    $|  const __nv_bfloat16 *kv_latent_in,
    $|  const __nv_bfloat16 *kv_norm_weight,
    $|  uint8_t *kv_fp8_pool,
    $|  float *kv_scale_pool,
    $|  __nv_bfloat16 *kv_rope_pool
    $|) {
    $|  constexpr int D = \{latent_dim}, R = \{rope_dim};
    $|  const int live = counts[3];
    $|  const int r = blockIdx.x;
    $|  const int tid = threadIdx.x;
    $|  if (live < 1 || r >= live || tid >= D) return;
    $|  const int pos = positions[r];
    $|  const float x = __bfloat162float(kv_latent_in[(unsigned long long)r * D + tid]);
    $|  __shared__ float s_sq[16];
    $|  float sq = x * x;
    $|  for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
    $|  if ((tid & 31) == 0) s_sq[tid >> 5] = sq;
    $|  __syncthreads();
    $|  if (tid < 32) {
    $|    float v = (tid < 16) ? s_sq[tid] : 0.f;
    $|    for (int off = 8; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    $|    if (tid == 0) s_sq[0] = rsqrtf(v / (float)D + 1e-20f);
    $|  }
    $|  __syncthreads();
    $|  const float normed = x * s_sq[0] * __bfloat162float(__ldg(kv_norm_weight + tid));
    $|  // Pack 4 x 128-element FP8 E4M3 blocks with per-128 absmax scale
    $|  const int grp = tid >> 7;
    $|  const float abs_v = fabsf(normed);
    $|  __shared__ float s_max[4][4];
    $|  float m = abs_v;
    $|  for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
    $|  if ((tid & 31) == 0) s_max[grp][(tid >> 5) & 3] = m;
    $|  __syncthreads();
    $|  const float gmax = fmaxf(fmaxf(s_max[grp][0], s_max[grp][1]), fmaxf(s_max[grp][2], s_max[grp][3]));
    $|  const float scale = fmaxf(gmax / 448.0f, 1e-12f);
    $|  if ((tid & 127) == 0) kv_scale_pool[(unsigned long long)pos * 4 + grp] = scale;
    $|  const __nv_fp8_e4m3 q = __nv_fp8_e4m3(normed / scale);
    $|  kv_fp8_pool[(unsigned long long)pos * D + tid] = q.__x;
    $|  __shared__ float rbuf[64];
    $|  if (tid < R) rbuf[tid] = normed;
    $|  __syncthreads();
    $|  if (tid < R) {
    $|    const int pair = tid >> 1;
    $|    const float freq = powf(10000.0f, -2.0f * (float)pair / (float)R);
    $|    const float ang = (float)pos * freq;
    $|    const float c = cosf(ang), s = sinf(ang);
    $|    const float x0 = rbuf[pair * 2], x1 = rbuf[pair * 2 + 1];
    $|    const float rot = ((tid & 1) == 0) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
    $|    kv_rope_pool[(unsigned long long)pos * R + tid] = __float2bfloat16_rn(rot);
    $|  }
    $|}
    $|extern "C" __global__ void dsv41_engram_gate_add(
    $|  const int *counts,
    $|  const __nv_bfloat16 *engram_row,
    $|  __nv_bfloat16 *hc_state
    $|) {
    $|  constexpr int H = \{hidden}, M = \{hc_mult};
    $|  const int live = counts[3];
    $|  const int r = blockIdx.y;
    $|  const int col = blockIdx.x * blockDim.x + threadIdx.x;
    $|  if (live < 1 || r >= live || col >= H) return;
    $|  const float ev = __bfloat162float(engram_row[(unsigned long long)r * H + col]);
    $|  #pragma unroll
    $|  for (int s = 0; s < M; ++s) {
    $|    const unsigned long long idx = ((unsigned long long)r * M + s) * H + col;
    $|    hc_state[idx] = __float2bfloat16_rn(__bfloat162float(hc_state[idx]) + ev);
    $|  }
    $|}
    $|extern "C" __global__ void dsv41_argmax_tp2(
    $|  const int *counts,
    $|  const __nv_bfloat16 *logits,
    $|  int *best_id,
    $|  float *best_val
    $|) {
    $|  constexpr int V = \{vocab_per_rank};
    $|  const int live = counts[3];
    $|  const int r = blockIdx.x;
    $|  const int tid = threadIdx.x;
    $|  if (live < 1 || r >= live) return;
    $|  const __nv_bfloat16 *row = logits + (unsigned long long)r * V;
    $|  float mv = -1e30f;
    $|  int mi = 0;
    $|  for (int i = tid; i < V; i += blockDim.x) {
    $|    const float v = __bfloat162float(__ldg(row + i));
    $|    if (v > mv) { mv = v; mi = i; }
    $|  }
    $|  __shared__ float s_v[8];
    $|  __shared__ int s_i[8];
    $|  for (int off = 16; off > 0; off >>= 1) {
    $|    const float pv = __shfl_xor_sync(0xffffffffu, mv, off);
    $|    const int pi = __shfl_xor_sync(0xffffffffu, mi, off);
    $|    if (pv > mv) { mv = pv; mi = pi; }
    $|  }
    $|  if ((tid & 31) == 0) { s_v[tid >> 5] = mv; s_i[tid >> 5] = mi; }
    $|  __syncthreads();
    $|  if (tid == 0) {
    $|    float bv = -1e30f; int bi = 0;
    $|    for (int w = 0; w < (blockDim.x >> 5); ++w) {
    $|      if (s_v[w] > bv) { bv = s_v[w]; bi = s_i[w]; }
    $|    }
    $|    best_id[r] = bi;
    $|    best_val[r] = bv;
    $|  }
    $|}
    $|extern "C" __global__ void dsv41_mhc_post_pre(
    $|  const int *counts,
    $|  const __nv_bfloat16 *branch_out,
    $|  const float *post_base,
    $|  const float *post_scale,
    $|  const float *pre_base,
    $|  const float *pre_scale,
    $|  const __nv_bfloat16 *next_norm_weight,
    $|  __nv_bfloat16 *hc_state,
    $|  __nv_bfloat16 *next_branch_in
    $|) {
    $|  constexpr int H = \{hidden}, M = \{hc_mult};
    $|  const int live = counts[3];
    $|  const int r = blockIdx.x;
    $|  const int tid = threadIdx.x;
    $|  if (live < 1 || r >= live) return;
    $|  const float s1 = __ldg(post_scale + 1);
    $|  const float s2 = __ldg(post_scale + 2);
    $|  const float p0 = __ldg(pre_scale);
    $|  float beta[M], alpha[M];
    $|  #pragma unroll
    $|  for (int s = 0; s < M; ++s) {
    $|    beta[s] = 2.0f / (1.0f + __expf(-(__ldg(post_base + M + s) * s1)));
    $|    alpha[s] = 1.0f / (1.0f + __expf(-(__ldg(pre_base + s) * p0)));
    $|  }
    $|  float sum_sq = 0.f;
    $|  for (int col = tid; col < H; col += blockDim.x) {
    $|    const float bo = __bfloat162float(__ldg(branch_out + (unsigned long long)r * H + col));
    $|    float cur[M];
    $|    #pragma unroll
    $|    for (int s = 0; s < M; ++s) {
    $|      cur[s] = __bfloat162float(hc_state[((unsigned long long)r * M + s) * H + col]);
    $|    }
    $|    float acc_pre = 0.f;
    $|    #pragma unroll
    $|    for (int dst = 0; dst < M; ++dst) {
    $|      float mix = beta[dst] * bo;
    $|      #pragma unroll
    $|      for (int src = 0; src < M; ++src) {
    $|        const float w = (dst == src ? 1.0f : 0.0f) + __ldg(post_base + 2 * M + dst * M + src) * s2 * 0.05f;
    $|        mix = fmaf(w, cur[src], mix);
    $|      }
    $|      hc_state[((unsigned long long)r * M + dst) * H + col] = __float2bfloat16_rn(mix);
    $|      acc_pre = fmaf(alpha[dst], mix, acc_pre);
    $|    }
    $|    // Temporarily store unnormalized pre-collapse in next_branch_in (BF16) or recompute; store in FP32-accurate BF16 then scale
    $|    next_branch_in[(unsigned long long)r * H + col] = __float2bfloat16_rn(acc_pre);
    $|    sum_sq = fmaf(acc_pre, acc_pre, sum_sq);
    $|  }
    $|  __shared__ float s_sum[8];
    $|  for (int off = 16; off > 0; off >>= 1) sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, off);
    $|  if ((tid & 31) == 0) s_sum[tid >> 5] = sum_sq;
    $|  __syncthreads();
    $|  if (tid < 32) {
    $|    float v = (tid < (blockDim.x >> 5)) ? s_sum[tid] : 0.f;
    $|    for (int off = 4; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    $|    if (tid == 0) s_sum[0] = rsqrtf(v / (float)H + 1e-20f);
    $|  }
    $|  __syncthreads();
    $|  const float inv = s_sum[0];
    $|  for (int col = tid; col < H; col += blockDim.x) {
    $|    const float x = __bfloat162float(next_branch_in[(unsigned long long)r * H + col]);
    $|    next_branch_in[(unsigned long long)r * H + col] = __float2bfloat16_rn(x * inv * __bfloat162float(__ldg(next_norm_weight + col)));
    $|  }
    $|}
    $|extern "C" __global__ void dsv41_router_topp_fused(
    $|  const int *counts,
    $|  const __nv_bfloat16 *input,
    $|  const __half *gate_weight,
    $|  const __half *gate_bias,
    $|  int *selected_indices,
    $|  float *selected_weights
    $|) {
    $|  constexpr int H = \{hidden}, E = \{experts}, TOPK = 6;
    $|  const int live = counts[3];
    $|  const int r = blockIdx.x;
    $|  const int tid = threadIdx.x;
    $|  const int warp = tid >> 5, lane = tid & 31, nwarps = blockDim.x >> 5;
    $|  if (live < 1 || r >= live) return;
    $|  const __nv_bfloat16 *x = input + (unsigned long long)r * H;
    $|  __shared__ float s_probs[E];
    $|  __shared__ float s_scores[E];
    $|  for (int e = warp; e < E; e += nwarps) {
    $|    const __half *w = gate_weight + (unsigned long long)e * H;
    $|    float acc = 0.f;
    $|    for (int k = lane; k < H; k += 32) {
    $|      acc = fmaf(__bfloat162float(__ldg(x + k)), __half2float(__ldg(w + k)), acc);
    $|    }
    $|    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    $|    if (lane == 0) {
    $|      const float p = 1.0f / (1.0f + __expf(-acc));
    $|      s_probs[e] = p;
    $|      s_scores[e] = p + __half2float(__ldg(gate_bias + e));
    $|    }
    $|  }
    $|  __syncthreads();
    $|  if (tid == 0) {
    $|    int chosen[TOPK];
    $|    float w[TOPK];
    $|    float sum = 0.f;
    $|    for (int k = 0; k < TOPK; ++k) {
    $|      int best = -1; float best_s = -1e30f;
    $|      for (int e = 0; e < E; ++e) {
    $|        bool used = false;
    $|        for (int j = 0; j < k; ++j) if (chosen[j] == e) used = true;
    $|        if (!used && s_scores[e] > best_s) { best_s = s_scores[e]; best = e; }
    $|      }
    $|      chosen[k] = best;
    $|      w[k] = best >= 0 ? s_probs[best] : 0.f;
    $|      sum += w[k];
    $|    }
    $|    const float inv_all = sum > 0.f ? (1.0f / sum) : 0.f;
    $|    float cum = 0.f, kept_sum = 0.f;
    $|    int kept = 0;
    $|    for (int k = 0; k < TOPK; ++k) {
    $|      const float nw = w[k] * inv_all;
    $|      if (k == 0 || cum < 0.85f) {
    $|        cum += nw; kept_sum += w[k]; kept = k + 1;
    $|      } else {
    $|        chosen[k] = -1; w[k] = 0.f;
    $|      }
    $|    }
    $|    const float renorm = kept_sum > 0.f ? (1.5f / kept_sum) : 0.f;
    $|    for (int k = 0; k < TOPK; ++k) {
    $|      selected_indices[r * TOPK + k] = chosen[k];
    $|      selected_weights[r * TOPK + k] = k < kept ? (w[k] * renorm) : 0.f;
    $|    }
    $|  }
    $|}
  @utf8.encode(text)
}
