///|
fn register_columns(hidden : Int32, workers : Int32) -> String {
  "for(int slot=0;slot<\{hidden/workers};++slot) { const int column = worker + slot*\{workers};"
}

///|
/// Fusion preserves the observable BF16 collapse and the declared normalization
/// tree. Only launch/publication placement changes, not floating-point order.
fn fused_collapse_norm_body(
  precision : @precision.HyperConnectionPrecision,
  workers : Int32,
  local_norm : Bool,
) -> String {
  let (_, hidden, _) = precision.geometry()
  let expression = (
    operation : @precision.RmsExpression,
    bindings : ArrayView[String],
  ) => {
    @arithmetic.scalar_expression(operation.program(), bindings) catch {
      _ => abort("invalid closed RMS expression")
    }
  }
  let square = expression(SquareUpdate, ["square_sum", "value"])
  let add = expression(SumUpdate, ["partial[worker]", "partial[worker + span]"])
  let eps = @luna_cuda_pointwise_aot.canonical_cuda_float_literal(
    precision.normalization_epsilon(),
  )
  let variance = expression(Variance, ["partial[0]", "\{hidden}.0f", eps])
  let inverse = @arithmetic.scalar_expression(
    @precision.ReciprocalRootLaw::ReciprocalSqrtFloat32.expression(),
    [variance],
  ) catch {
    _ => abort("invalid RMS root expression")
  }
  let staged = workers >= 32 && hidden <= 4096
  let barrier = if local_norm { "" } else { "__syncthreads();" }
  let unroll = if local_norm { "#pragma unroll" } else { "" }
  let columns = if local_norm {
    register_columns(hidden, workers)
  } else {
    "for (int column = worker; column < \{hidden}; column += \{workers}) {"
  }
  let square_columns = if local_norm {
    "for(int slot=0;slot<\{hidden/workers};++slot) {"
  } else {
    columns
  }
  let gamma = if local_norm {
    "__bfloat162float(gamma[slot])"
  } else {
    "__bfloat162float(norm_weight[column])"
  }
  let read = if local_norm {
    "__bfloat162float(kept[slot])"
  } else if staged {
    "__bfloat162float(stage[column])"
  } else {
    "__bfloat162float(collapsed[base_index + column])"
  }
  let last = if staged { 32 } else { 1 }
  let finish = if staged {
    (
      $|  if (worker < 32) {
      $|    float folded = partial[worker];
      $|    #pragma unroll
      $|    for(int span=16; span; span>>=1) {
      $|      const float peer=__shfl_down_sync(0xffffffffU,folded,span);
      $|      if(worker<span) folded=__fadd_rn(folded,peer);
      $|    }
      $|    if(!worker)partial[0]=folded;
      $|  }
      $|  __syncthreads();
    )
  } else {
    ""
  }
  let publish = expression(WeightedPublish, [read, "norm_inverse", gamma])
  (
    $|  \{barrier}
    $|  __shared__ float partial[\{workers}];
    $|  const unsigned long long base_index = (unsigned long long)row * \{hidden};
    $|  float square_sum = 0.0f;
    $|  \{unroll}
    $|  \{square_columns}
    $|    const float value = \{read};
    $|    square_sum = \{square};
    $|  }
    $|  partial[worker] = square_sum; __syncthreads();
    $|  for (int span = \{workers / 2}; span >= \{last}; span >>= 1) {
    $|    if (worker < span) partial[worker] = \{add};
    $|    __syncthreads();
    $|  }
    $|  \{finish}
    $|  const float norm_inverse = \{inverse};
    $|  \{unroll}
    $|  \{columns}
    $|    normalized[base_index + column] = \{publish};
    $|  }
  )
}
