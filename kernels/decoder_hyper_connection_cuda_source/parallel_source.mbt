///|
/// Cooperative products, ordered scalar folds, and disjoint control outputs.
/// Three launches implement the physical plan's explicit publication edges.
/// scratch = inverse[rows], mixes[rows, controls]. No runtime allocation.
pub fn ordered_control_tiles_source(
  precision : @precision.HyperConnectionPrecision,
  schedule : @physical.OrderedControlPlan,
  symbol_prefix~ : String,
) -> Bytes raise DecoderHyperConnectionCudaSourceError {
  let (width, hidden, rows) = precision.geometry()
  guard valid_hyper_connection_symbol(symbol_prefix) &&
    width <= 16 &&
    hidden <= 65536 &&
    schedule.geometry() == (rows, width * (width + 2)) &&
    precision.control_square_law() is OrderedFloat32 &&
    precision.control_dot_law() is OrderedFloat32 else {
    raise InvalidNumericalContract
  }
  let tile = schedule.product_tile()
  let workers = schedule.workers()
  control_tiles_source(precision, workers, tile, false, false, symbol_prefix~)
}

///|
pub fn parallel_control_tiles_source(
  precision : @precision.HyperConnectionPrecision,
  schedule : @physical.ParallelControlPlan,
  symbol_prefix~ : String,
) -> Bytes raise DecoderHyperConnectionCudaSourceError {
  let checked = @physical.ParallelControlPlan::new(precision) catch {
    _ => raise InvalidNumericalContract
  }
  guard valid_hyper_connection_symbol(symbol_prefix) &&
    schedule.geometry() == checked.geometry() &&
    schedule.workers() == checked.workers() else {
    raise InvalidNumericalContract
  }
  control_tiles_source(
    precision,
    schedule.workers(),
    schedule.workers(),
    true,
    checked.fuses_normalization(),
    symbol_prefix~,
  )
}

///|
fn control_tiles_source(
  precision : @precision.HyperConnectionPrecision,
  workers : Int32,
  tile : Int32,
  parallel : Bool,
  fused_norm : Bool,
  symbol_prefix~ : String,
  fused_sinkhorn~ : Bool = false,
) -> Bytes raise DecoderHyperConnectionCudaSourceError {
  let (width, hidden, rows) = precision.geometry()
  let subgroup_matrix = fused_sinkhorn &&
    (@physical.ControlTailFusion::new(precision, subgroup_width=32) catch {
      _ => raise InvalidNumericalContract
    }).matrix_subgroup() ==
    32
  let sinkhorn_parameters = if fused_sinkhorn {
    ", float *combination"
  } else {
    ""
  }
  let sinkhorn_storage = if fused_sinkhorn {
    "__shared__ float local_combination[\{width*width}];"
  } else {
    ""
  }
  let sinkhorn_body = if fused_sinkhorn && !subgroup_matrix {
    fused_sinkhorn_body(precision, symbol_prefix)
  } else {
    ""
  }
  let subgroup_body = if subgroup_matrix {
    subgroup_sinkhorn_body(precision)
  } else {
    ""
  }
  let flattened = width * hidden
  let controls = width * (width + 2)
  let suffix = if parallel { "tree_tiles_v1" } else { "ordered_tiles_v1" }
  let norm_parameters = if fused_norm {
    ", const __nv_bfloat16 *norm_weight, __nv_bfloat16 *normalized"
  } else {
    ""
  }
  let publish = control_expression(Publish, ["sum"])
  let stage_norm = fused_norm && workers >= 32 && hidden <= 4096
  // Only a fixed, small per-thread stripe can bypass the CTA exchange.
  // Own the exact RMS columns even when the overlap macro is set.
  let local_norm = stage_norm && hidden % workers == 0 && hidden / workers <= 16
  let stage = if local_norm {
    "__nv_bfloat16 kept[\{hidden/workers}];\n#pragma unroll"
  } else if stage_norm {
    "__shared__ __nv_bfloat16 stage[\{hidden}];"
  } else {
    ""
  }
  let retain = if local_norm {
    "kept[slot]=isfinite(sum)?\{publish}:collapsed[(unsigned long long)row*\{hidden}+column];"
  } else if stage_norm {
    "stage[column]=isfinite(sum)?\{publish}:collapsed[(unsigned long long)row*\{hidden}+column];"
  } else {
    ""
  }
  let norm_body = if fused_norm {
    fused_collapse_norm_body(precision, workers, local_norm)
  } else {
    ""
  }
  let norm_eps = @luna_cuda_pointwise_aot.canonical_cuda_float_literal(
    precision.normalization_epsilon(),
  )
  let eps = @luna_cuda_pointwise_aot.canonical_cuda_float_literal(
    precision.control_epsilon(),
  )
  let root = control_root_source(
    "__fadd_rn(__fdiv_rn(sum, \{flattened}.0f), \{norm_eps})",
    precision.control_root_law(),
  )
  let (weight_type, operand, publication) = match precision.control_law() {
    NormalizedBf16Projection =>
      (
        "__nv_bfloat16", "__fmul_rn(__bfloat162float(streams[input_base + column]), inverse)",
        "dot",
      )
    F32ProjectionThenNormalize =>
      (
        "float", "__bfloat162float(streams[input_base + column])", "__fmul_rn(dot, inverse)",
      )
  }
  let weight = if precision.control_law() is NormalizedBf16Projection {
    "__bfloat162float(function_weights[weight_base + column])"
  } else {
    "function_weights[weight_base + column]"
  }
  let sigmoid = control_sigmoid_source(precision.control_sigmoid_law())
  let pre = control_expression(PreOffset, [
    "\{symbol_prefix}_sigmoid(pre_logit)",
    eps,
  ])
  let post = control_expression(PostScale, [
    "\{symbol_prefix}_sigmoid(post_logit)",
  ])
  let pre_logit = control_vector_affine_source(
    "stream",
    "0",
    precision.control_vector_affine_law(),
  )
  let post_logit = control_vector_affine_source(
    "p",
    "1",
    precision.control_vector_affine_law(),
  )
  let affine = matrix_affine_source(
    "control_index",
    precision.control_matrix_affine_law(),
  )
  let exponential = control_expression(SoftmaxWeight, [affine, "maximum"])
  let probability = control_expression(SoftmaxPublish, [
    "initial_combination[index]", "sum", eps,
  ])
  let collapse = control_expression(CollapseUpdate, [
    "sum",
    "pre[stream]",
    "streams[input_base + (unsigned long long)stream * \{hidden}ULL + column]",
  ])
  let matrix_sum = matrix_sum_helper(
    precision.matrix_sum_law(),
    width,
    "\{symbol_prefix}_matrix_sum",
  )
  let sum_update = if precision.matrix_sum_law() is OrderedFloat32 {
    "sum = __fadd_rn(sum, value);"
  } else {
    ""
  }
  let sum_finish = if precision.matrix_sum_law() is ButterflyFloat32 {
    "sum = \{symbol_prefix}_matrix_sum(initial_combination + matrix_base + destination * \{width}, 1);"
  } else {
    ""
  }
  let parallel_initial = fused_sinkhorn &&
    (@physical.ControlTailFusion::new(precision, subgroup_width=32) catch {
      _ => raise InvalidNumericalContract
    }).initial_control_subgroup() ==
    32
  // Slot is independent of threadIdx.x so the compiler can scalarize
  // every element. Only the shared fallback can change column ownership.
  let columns = if local_norm {
    register_columns(hidden, workers)
  } else if subgroup_matrix && parallel_initial && workers > 32 {
    (
      $|#ifdef LF_HC_OVERLAP
      $|  for (int column = worker - 32; worker >= 32 && column < \{hidden}; column += \{workers-32}) {
      $|#else
      $|  for (int column = worker; column < \{hidden}; column += \{workers}) {
      $|#endif
    )
  } else {
    "for (int column = worker; column < \{hidden}; column += \{workers}) {"
  }
  let preload = if local_norm {
    (
      $|  __nv_bfloat16 gamma[\{hidden/workers}];
      $|  #pragma unroll
      $|  for(int i=0;i<\{hidden/workers};i++) gamma[i]=norm_weight[worker+i*\{workers}];
    )
  } else {
    ""
  }
  let initial_controls = if parallel_initial {
    subgroup_initial_controls(precision, symbol_prefix)
  } else {
    (
      $|  if (worker == 0) {
      $|    valid = 1;
      $|    for (int i = 0; i < \{controls}; ++i) if (!isfinite(base[i])) valid = 0;
      $|    for (int i = 0; i < 3; ++i) if (!isfinite(scale[i])) valid = 0;
      $|    if (valid) {
      $|      const unsigned long long vector_base = (unsigned long long)row * \{width};
      $|      for (int stream = 0; stream < \{width}; ++stream) {
      $|        const float pre_logit = \{pre_logit}; pre[stream] = \{pre};
      $|        const int p = \{width} + stream; const float post_logit = \{post_logit}; post[vector_base + stream] = \{post};
      $|      }
      $|      const unsigned long long matrix_base = (unsigned long long)row * \{width * width};
      $|      for (int destination = 0; destination < \{width}; ++destination) {
      $|        int control_index = 2 * \{width} + destination * \{width}; float maximum = \{affine};
      $|        for (int source = 1; source < \{width}; ++source) { control_index = 2 * \{width} + destination * \{width} + source; const float value = \{affine}; if (value > maximum) maximum = value; }
      $|        float sum = 0.0f;
      $|        for (int source = 0; source < \{width}; ++source) {
      $|          control_index = 2 * \{width} + destination * \{width} + source;
      $|          const float value = \{exponential}; const unsigned long long index = matrix_base + destination * \{width} + source;
      $|          initial_combination[index] = value; \{sum_update}
      $|        }
      $|        \{sum_finish}
      $|        for (int source = 0; source < \{width}; ++source) { const unsigned long long index = matrix_base + destination * \{width} + source; initial_combination[index] = \{probability}; }
      $|      }
      $|\{sinkhorn_body}
      $|    }
      $|  }
    )
  }
  let square_fold = if parallel {
    (
      $|  float sum = 0.0f;
      $|  for (int column = worker; column < \{flattened}; column += \{workers}) {
      $|    const float x = __bfloat162float(streams[(unsigned long long)row * \{flattened} + column]);
      $|    sum = __fadd_rn(sum, isfinite(x) ? __fmul_rn(x, x) : NAN);
      $|  }
      $|  products[worker] = sum;
      $|  __syncthreads();
      $|  for (int stride = \{workers / 2}; stride > 0; stride >>= 1) {
      $|    if (worker < stride) products[worker] = __fadd_rn(products[worker], products[worker + stride]);
      $|    __syncthreads();
      $|  }
      $|  sum = products[0];
    )
  } else {
    (
      $|  float sum = 0.0f;
      $|  for (int start = 0; start < \{flattened}; start += \{tile}) {
      $|    const int count = min(\{tile}, \{flattened} - start);
      $|    for (int i = worker; i < count; i += \{workers}) {
      $|      const float x = __bfloat162float(streams[(unsigned long long)row * \{flattened} + start + i]);
      $|      products[i] = isfinite(x) ? __fmul_rn(x, x) : NAN;
      $|    }
      $|    __syncthreads();
      $|    if (worker == 0) for (int i = 0; i < count; ++i) sum = __fadd_rn(sum, products[i]);
      $|    __syncthreads(); // readers retire before the next product tile
      $|  }
    )
  }
  let dot_fold = if parallel {
    (
      $|  for (int column = worker; column < \{flattened}; column += \{workers}) {
      $|    dot = __fadd_rn(dot, __fmul_rn(\{operand}, \{weight}));
      $|  }
      $|  products[worker] = dot;
      $|  __syncthreads();
      $|  for (int stride = \{workers / 2}; stride > 0; stride >>= 1) {
      $|    if (worker < stride) products[worker] = __fadd_rn(products[worker], products[worker + stride]);
      $|    __syncthreads();
      $|  }
      $|  dot = products[0];
    )
  } else {
    (
      $|  for (int start = 0; start < \{flattened}; start += \{tile}) {
      $|    const int count = min(\{tile}, \{flattened} - start);
      $|    for (int i = worker; i < count; i += \{workers}) {
      $|      const int column = start + i;
      $|      products[i] = __fmul_rn(\{operand}, \{weight});
      $|    }
      $|    __syncthreads();
      $|    if (worker == 0) for (int i = 0; i < count; ++i) dot = __fadd_rn(dot, products[i]);
      $|    __syncthreads();
      $|  }
    )
  }
  @utf8.encode(
    (
      $|#include <cuda_bf16.h>
      $|#include <math.h>
      $|#include <stdint.h>
      $|__device__ __forceinline__ float \{symbol_prefix}_sigmoid(float x) { \{sigmoid} }
      $|\{matrix_sum}
      $|extern "C" __global__ void \{symbol_prefix}_square_\{suffix}(const int32_t *counts, const __nv_bfloat16 *streams, float *scratch) {
      $|  const int live_rows = counts[3], row = blockIdx.x, worker = threadIdx.x;
      $|  if (live_rows < 0 || live_rows > \{rows} || row >= live_rows || blockDim.x != \{workers}) return;
      $|  __shared__ float products[\{tile}];
      $|\{square_fold}
      $|  if (worker == 0) scratch[row] = \{root};
      $|}
      $|extern "C" __global__ void \{symbol_prefix}_project_\{suffix}(const int32_t *counts, const __nv_bfloat16 *streams, const \{weight_type} *function_weights, float *scratch) {
      $|  const int row = blockIdx.x / \{controls}, output = blockIdx.x % \{controls}, worker = threadIdx.x;
      $|  const int live_rows = counts[3]; if (live_rows < 0 || live_rows > \{rows} || row >= live_rows || blockDim.x != \{workers}) return;
      $|  const float inverse = scratch[row]; if (!isfinite(inverse)) return;
      $|  const unsigned long long input_base = (unsigned long long)row * \{flattened};
      $|  const unsigned long long weight_base = (unsigned long long)output * \{flattened};
      $|  __shared__ float products[\{tile}]; float dot = 0.0f;
      $|\{dot_fold}
      $|  if (worker == 0) scratch[\{rows} + (unsigned long long)row * \{controls} + output] = \{publication};
      $|}
      $|extern "C" __global__ void \{symbol_prefix}_function_\{suffix}(const int32_t *counts, const __nv_bfloat16 *streams, const float *scratch, const float *base, const float *scale, float *post, float *initial_combination, __nv_bfloat16 *collapsed\{norm_parameters}\{sinkhorn_parameters}) {
      $|  const int live_rows = counts[3], row = blockIdx.x, worker = threadIdx.x;
      $|  if (live_rows < 0 || live_rows > \{rows} || row >= live_rows || blockDim.x != \{workers}) return;
      $|  if (!isfinite(scratch[row])) return;
      $|  const float *mixes = scratch + \{rows} + (unsigned long long)row * \{controls};
      $|  const unsigned long long input_base = (unsigned long long)row * \{flattened};
      $|  __shared__ float pre[\{width}]; __shared__ int valid;
      $|  \{sinkhorn_storage}
      $|\{preload}
      $|\{initial_controls}
      $|  __syncthreads(); if (!valid) return;
      $|\{subgroup_body}
      $|\{stage}
      $|\{columns}
      $|    float sum = 0.0f;
      $|    for (int stream = 0; stream < \{width}; ++stream) sum = \{collapse};
      $|    if (isfinite(sum)) collapsed[(unsigned long long)row * \{hidden} + column] = \{publish};
      $|    \{retain}
      $|  }
      $|\{norm_body}
      $|}
      $|
    ),
  )
}
