///|
pub struct RecurrentDeltaCudaSource {
  priv plan : @precision.RecurrentDeltaPrecision
  priv symbol : String
  priv source : Bytes
  priv block : Int32
  priv chunk : @physical.ChunkDeltaPlan?
}

///|
/// One CTA owns a sequence/head and each value lane owns an ordered key fold.
/// Lane-private state survives across the sequence's token recurrence.
/// Slots must be exclusive within a frame; the scheduler owns that guarantee.
pub fn recurrent_delta_source(
  plan : @precision.RecurrentDeltaPrecision,
  symbol~ : String,
  retain_first~ : Bool = false,
) -> RecurrentDeltaCudaSource raise {
  let (heads, keys, values) = plan.geometry()
  let (rows, sequences, slots) = plan.capacity()
  // Slot zero owns live history. Slot p stores the state after p inputs.
  guard !retain_first ||
    (
      (slots == 2 || slots == 3) &&
      sequences == 1 &&
      rows >= slots &&
      plan.evaluation() is OrderedTokenFloat32
    ) else {
    raise @precision.PrecisionPlanError::NoImplementation
  }
  let live_slots = if retain_first { 1 } else { slots }
  let checkpoint = if retain_first {
    (if slots == 2 {
      "if(rows==2 && row==0)"
    } else {
      "if(rows<=3 && row+1<rows)"
    }) +
    " {\n    #pragma unroll\n    for(int k=0;k<\{keys};++k) state[(row+1)*\{heads}ULL*\{keys}ULL*\{values}ULL+state_base+(unsigned long long)k*\{values}ULL+lane]=memory_state[k];\n    }"
  } else {
    ""
  }
  guard keys <= 256 &&
    values <= 256 &&
    heads <= 65535 &&
    !symbol.is_empty() &&
    symbol.length() <= 128 &&
    symbol[0] is ('a'..<='z' | 'A'..<='Z' | '_') &&
    symbol.all(c => c is ('a'..<='z' | 'A'..<='Z' | '0'..<='9' | '_')) else {
    raise @precision.PrecisionPlanError::NoImplementation
  }
  if plan.evaluation() is ChunkTriangularFloat32 {
    return chunk_delta_source(plan, symbol~)
  }
  let block = ((if keys > values { keys } else { values }) + 31) / 32 * 32
  let epsilon = @literal.canonical_cuda_float_literal(
    plan.normalization_epsilon(),
  )
  fn scalar(
    operation : @precision.RecurrentDeltaExpression,
    bindings : ArrayView[String],
  ) -> String raise {
    @arithmetic.scalar_expression(plan.expression(operation), bindings)
  }
  let scale = scalar(QueryScale, ["\{keys}.0f"])
  let decay_input = match plan.decay_layout() {
    PerKeyComponent => "log_decay[qbase+lane]"
    PerValueHead => "log_decay[(unsigned long long)row*\{heads}ULL+head]"
  }
  // Per-key decay follows value heads even when Q/K heads are grouped.
  let decay_input = if plan.decay_layout() is PerKeyComponent &&
    (
      plan.query_key_head_count() != heads ||
      plan.query_key_row_stride() != heads.to_int64() * keys.to_int64()
    ) {
    "log_decay[((unsigned long long)row*\{heads}ULL+head)*\{keys}ULL+lane]"
  } else {
    decay_input
  }
  let decay = scalar(Decay, [decay_input])
  let query_heads = plan.query_key_head_count()
  let query_head = if query_heads == heads {
    "head"
  } else {
    "(head/\{heads / query_heads})"
  }
  let query_base = if plan.query_key_row_stride() ==
    query_heads.to_int64() * keys.to_int64() {
    "((unsigned long long)row*\{query_heads}ULL+\{query_head})*\{keys}ULL"
  } else {
    "(unsigned long long)row*\{plan.query_key_row_stride()}ULL+\{query_head}*\{keys}ULL"
  }
  let value_base = if plan.value_row_stride() ==
    heads.to_int64() * values.to_int64() {
    "((unsigned long long)row*\{heads}ULL+head)*\{values}ULL"
  } else {
    "(unsigned long long)row*\{plan.value_row_stride()}ULL+head*\{values}ULL"
  }
  let output_index = if plan.value_row_stride() ==
    heads.to_int64() * values.to_int64() {
    "vbase+lane"
  } else {
    "((unsigned long long)row*\{heads}ULL+head)*\{values}ULL+lane"
  }
  let square = plan.fold(SquareUpdate)
  let qs = @arithmetic.scalar_expression(square.update, ["qs", "q[k]"])
  let ks = @arithmetic.scalar_expression(square.update, ["ks", "kn[k]"])
  let qinv = scalar(NormInverse, ["qs", epsilon])
  let kinv = scalar(NormInverse, ["ks", epsilon])
  let q = scalar(QueryNormalize, ["q[lane]", "qinv", "qscale"])
  let k = scalar(KeyNormalize, ["kn[lane]", "kinv"])
  let state_decay = scalar(StateDecay, ["memory_state[k]", "decay[k]"])
  let read = @arithmetic.scalar_expression(plan.fold(DotUpdate).update, [
    "read", "memory_state[k]", "kn[k]",
  ])
  let delta = scalar(Delta, ["value[vbase+lane]", "read", "b"])
  let update = scalar(StateUpdate, ["memory_state[k]", "kn[k]", "delta"])
  let result = @arithmetic.scalar_expression(plan.fold(DotUpdate).update, [
    "result", "memory_state[k]", "q[k]",
  ])
  let publish = scalar(Publish, ["result"])
  let text =
    $|#include <cuda_bf16.h>
    $|#include <stdint.h>
    $|#include <math.h>
    $|extern "C" __global__ void \{symbol}(const int *counts, const int *offsets, const int *slots, const int *reset, const __nv_bfloat16 *query, const __nv_bfloat16 *key, const __nv_bfloat16 *value, const float *log_decay, const __nv_bfloat16 *beta, float *state, __nv_bfloat16 *output) {
    $|  const int sequences=counts[2], rows=counts[3], sequence=blockIdx.x, head=blockIdx.y, lane=threadIdx.x;
    $|  if(sequences<=0||sequences>\{sequences}||rows<=0||rows>\{rows}||sequence>=sequences||head>=\{heads}) return;
    $|  const int begin=offsets[sequence], end=offsets[sequence+1], slot=slots[sequence];
    $|  if(begin<0||end<=begin||end>rows||slot<0||slot>=\{live_slots}) return;
    $|  const unsigned long long state_base=((unsigned long long)slot*\{heads}ULL+head)*\{keys}ULL*\{values}ULL;
    $|  const int is_reset=reset[sequence];
    $|  float memory_state[\{keys}];
    $|  if(lane<\{values}) {
    $|    if(is_reset) {
    $|      #pragma unroll
    $|      for(int k=0;k<\{keys};++k) memory_state[k]=0.0f;
    $|    } else {
    $|      #pragma unroll
    $|      for(int k=0;k<\{keys};++k) memory_state[k]=state[state_base+(unsigned long long)k*\{values}ULL+lane];
    $|    }
    $|  }
    $|  __shared__ float q[\{keys}], kn[\{keys}], decay[\{keys}], qinv, kinv, b;
    $|  const float qscale=\{scale};
    $|  for(int row=begin;row<end;++row) {
    $|    const unsigned long long qbase=\{query_base};
    $|    const unsigned long long vbase=\{value_base};
    $|    if(lane<\{keys}) { q[lane]=__bfloat162float(query[qbase+lane]); kn[lane]=__bfloat162float(key[qbase+lane]); decay[lane]=\{decay}; }
    $|    __syncthreads();
    $|    if(lane==0) {
    $|      float qs=0.0f,ks=0.0f;
    $|      for(int k=0;k<\{square.extent};++k) { qs=\{qs}; ks=\{ks}; }
    $|      qinv=\{qinv}; kinv=\{kinv};
    $|      b=__bfloat162float(beta[(unsigned long long)row*\{heads}ULL+head]);
    $|    }
    $|    __syncthreads();
    $|    if(lane<\{keys}) { q[lane]=\{q}; kn[lane]=\{k}; }
    $|    __syncthreads();
    $|    if(lane<\{values}) {
    $|      float read=0.0f;
    $|      #pragma unroll
    $|      for(int k=0;k<\{keys};++k) { memory_state[k]=\{state_decay}; read=\{read}; }
    $|      const float delta=\{delta};
    $|      float result=0.0f;
    $|      #pragma unroll
    $|      for(int k=0;k<\{keys};++k) { memory_state[k]=\{update}; result=\{result}; }
    $|      output[\{output_index}]=\{publish};
    $|    \{checkpoint}
    $|    }
    $|    __syncthreads();
    $|  }
    $|  if(lane<\{values}) {
    $|    #pragma unroll
    $|    for(int k=0;k<\{keys};++k) state[state_base+(unsigned long long)k*\{values}ULL+lane]=memory_state[k];
    $|  }
    $|}
  { plan, symbol, source: @utf8.encode(text), block, chunk: None, }
}

///|
pub fn RecurrentDeltaCudaSource::plan(
  self : Self,
) -> @precision.RecurrentDeltaPrecision {
  self.plan
}

///|
pub fn RecurrentDeltaCudaSource::symbol(self : Self) -> String {
  self.symbol
}

///|
pub fn RecurrentDeltaCudaSource::source_bytes(self : Self) -> Bytes {
  self.source
}

///|
pub fn RecurrentDeltaCudaSource::launch(self : Self) -> (Int32, Int32, Int32) {
  let (_, sequences, _) = self.plan.capacity()
  let (heads, _, _) = self.plan.geometry()
  (sequences, heads, self.block)
}
