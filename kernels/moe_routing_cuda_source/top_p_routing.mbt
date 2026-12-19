///|
/// Pure MoonBit AOT CUDA generator for DeepSeek-V4.1 MoE dynamic Top-P expert
/// routing (`EXPERT_TOPP=0.85`). Selects up to `top_k` experts by biased
/// sigmoid score, then prunes tail experts once cumulative normalized weight
/// reaches `top_p` (writing `-1` to pruned slots so downstream MoE grouping
/// skips them cleanly), cutting active MoE LPDDR5X traffic by ~20-30%.
pub fn moe_top_p_routing_source(
  symbol~ : String,
  rows~ : Int32,
  experts~ : Int32,
  top_k~ : Int32,
  top_p~ : Double = 0.85,
  route_scale~ : Double = 1.0,
) -> Bytes {
  let top_p_lit = @literal.canonical_cuda_float_literal(top_p)
  let scale_lit = @literal.canonical_cuda_float_literal(route_scale)
  let text =
    $|#include <cuda_bf16.h>
    $|#include <math.h>
    $|#include <stdint.h>
    $|extern "C" __global__ void \{symbol}(
    $|  const int *counts,
    $|  const __nv_bfloat16 *logits,
    $|  const float *bias,
    $|  int *selected_indices,
    $|  float *selected_weights
    $|) {
    $|  const int row = blockIdx.x, lane = threadIdx.x, live = counts[3];
    $|  if (live <= 0 || live > \{rows} || row >= live) return;
    $|  __shared__ float scores[\{experts}];
    $|  __shared__ float probs[\{experts}];
    $|  for (int e = lane; e < \{experts}; e += blockDim.x) {
    $|    const float z = __bfloat162float(logits[(unsigned long long)row * \{experts}ULL + e]);
    $|    const float p = __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-z)));
    $|    probs[e] = p;
    $|    scores[e] = __fadd_rn(p, bias[e]);
    $|  }
    $|  __syncthreads();
    $|  if (lane == 0) {
    $|    int chosen[\{top_k}];
    $|    float w[\{top_k}];
    $|    float sum = 0.0f;
    $|    for (int k = 0; k < \{top_k}; ++k) {
    $|      int best = -1;
    $|      float best_s = -1.0e30f;
    $|      for (int e = 0; e < \{experts}; ++e) {
    $|        bool used = false;
    $|        for (int j = 0; j < k; ++j) if (chosen[j] == e) used = true;
    $|        if (!used && scores[e] > best_s) { best_s = scores[e]; best = e; }
    $|      }
    $|      chosen[k] = best;
    $|      w[k] = best >= 0 ? probs[best] : 0.0f;
    $|      sum = __fadd_rn(sum, w[k]);
    $|    }
    $|    const float inv_all = sum > 0.0f ? __fdiv_rn(1.0f, sum) : 0.0f;
    $|    float cum = 0.0f;
    $|    float kept_sum = 0.0f;
    $|    int kept = 0;
    $|    for (int k = 0; k < \{top_k}; ++k) {
    $|      const float norm_w = __fmul_rn(w[k], inv_all);
    $|      if (k == 0 || cum < \{top_p_lit}) {
    $|        cum = __fadd_rn(cum, norm_w);
    $|        kept_sum = __fadd_rn(kept_sum, w[k]);
    $|        kept = k + 1;
    $|      } else {
    $|        chosen[k] = -1;
    $|        w[k] = 0.0f;
    $|      }
    $|    }
    $|    const float renorm = kept_sum > 0.0f ? __fdiv_rn(\{scale_lit}, kept_sum) : 0.0f;
    $|    for (int k = 0; k < \{top_k}; ++k) {
    $|      selected_indices[row * \{top_k} + k] = chosen[k];
    $|      selected_weights[row * \{top_k} + k] = k < kept ? __fmul_rn(w[k], renorm) : 0.0f;
    $|    }
    $|  }
    $|}
  @utf8.encode(text)
}
