///|
pub struct RecurrentBlockCudaSource {
  priv plan : @precision.RecurrentBlockPrecision
  priv prefix : String
  priv packed_output : Bool
  priv fused_step : String?
  priv source : Bytes
  priv delta : @delta.RecurrentDeltaCudaSource
  priv convolution : @convolution.CausalConvolutionCudaSource
  priv input_region : @matrix.SegmentedMatrixPlan?
  priv matrix_staging : @matrix.MatrixStaging
  priv matrix_tile_rows : Int32
  priv matrix_reuse_minimum_inner : Int32
}

///|
/// Per-output parallel projections preserve the ordered numerical contract.
/// These are executable correctness-first schedules, not tensor-core GEMM.
pub fn recurrent_block_source(
  plan : @precision.RecurrentBlockPrecision,
  symbol_prefix~ : String,
  retain_first~ : Bool = false,
  packed_output~ : Bool = false,
  fuse_input_projections~ : Bool = false,
  matrix_staging~ : @matrix.MatrixStaging = Synchronous,
  matrix_tile_rows~ : Int32 = 16,
  matrix_reuse_minimum_inner~ : Int32 = 0,
) -> RecurrentBlockCudaSource raise {
  guard matrix_tile_rows is (16 | 32) &&
    (matrix_tile_rows == 16 || plan.projection_law() != ScalarFloat32) else {
    raise @precision.PrecisionPlanError::NoImplementation
  }
  // The recurrent renderer validates the prefix as a CUDA identifier.
  let delta = @delta.recurrent_delta_source(
    plan.delta(),
    retain_first~,
    symbol=symbol_prefix + "_delta",
  )
  let convolution = @convolution.causal_convolution_source(
    plan.convolution(),
    retain_first~,
    symbol=symbol_prefix + "_conv",
  )
  let (hidden, rank) = plan.projection_geometry()
  let (heads, dimension, _) = plan.delta().geometry()
  let (channels, _) = plan.convolution().geometry()
  let (rows, _, _) = plan.delta().capacity()
  guard !packed_output ||
    (
      plan.projection_law() == ShapeAwareFloat32 &&
      plan.publication() == ReduceFloat32BeforeRound &&
      channels % 32 == 0 &&
      channels <= 4096 &&
      hidden % 8 == 0
    ) else {
    raise @precision.PrecisionPlanError::NoImplementation
  }
  let shapes = [
    (hidden, channels),
    (hidden, channels),
    (hidden, channels),
    (hidden, rank),
    (rank, channels),
    (hidden, heads),
    (hidden, rank),
    (rank, channels),
    (channels, hidden),
  ]
  let indices = [0, 1, 2, 3, 4, 5, 8, 9, 15]
  let input_region = if fuse_input_projections {
    Some(
      @matrix.SegmentedMatrixPlan::new(
        [channels, channels, channels, rank, heads, rank].map(columns => {
          @matrix.MatrixTilePlan::new(
            rows~,
            columns~,
            inner=hidden,
            law=plan.projection_law(),
            staging=matrix_staging,
            tile_rows=matrix_tile_rows,
            tile_columns=1024 / matrix_tile_rows,
            minimum_row_reuse_inner=matrix_reuse_minimum_inner,
          )
        }),
      ),
    )
  } else {
    None
  }
  for (_, output_width) in shapes {
    guard rows.to_int64() * output_width.to_int64() <= 2147483647L * 256L else {
      raise @precision.PrecisionPlanError::NoImplementation
    }
  }
  let fused_symbol = symbol_prefix + "_fused_kda"
  let (fused_step, initial_source) = match
    fused_kda_step_plan_source(plan, symbol=fused_symbol, retain_first~) {
    Some(fused_bytes) => (Some(fused_symbol), fused_bytes)
    None =>
      (None, convolution.source_bytes() + b"\n" + delta.source_bytes())
  }
  let mut source = initial_source
  for index, (input_width, output_width) in shapes {
    if input_region is Some(_) && indices[index] is (0 | 1 | 2 | 3 | 5 | 8) {
      continue
    }
    let symbol = symbol_prefix + "_" + indices[index].to_string()
    let partial = indices[index] == 15 &&
      plan.publication() == ReduceFloat32BeforeRound
    let projection = if partial && packed_output {
      packed_partial(symbol + "_k32", rows, input_width, output_width)
    } else if plan.projection_law() != ScalarFloat32 {
      @tiled.dense_source(
        @matrix.MatrixTilePlan::new(
          rows~,
          columns=output_width,
          inner=input_width,
          law=plan.projection_law(),
          staging=matrix_staging,
          tile_rows=matrix_tile_rows,
          tile_columns=1024 / matrix_tile_rows,
          minimum_row_reuse_inner=matrix_reuse_minimum_inner,
        ),
        symbol~,
        partial_float32=partial,
      )
    } else if partial {
      @tiled.scalar_partial_source(
        rows~,
        columns=output_width,
        inner=input_width,
        symbol~,
      )
    } else {
      @projection.dense_projection_bf16_source(
        input_width~,
        output_width~,
        maximum_rows=rows,
        function_symbol=symbol,
      ).source_bytes()
    }
    source = source + b"\n" + projection
  }
  if input_region is Some(region) {
    source = source +
      b"\n" +
      @tiled.segmented_source(region, symbol=symbol_prefix + "_inputs")
  }
  if plan.publication() == ReduceFloat32BeforeRound {
    source = source +
      b"\n" +
      @tiled.publication_source(
        rows~,
        width=hidden,
        symbol=symbol_prefix + "_16",
      )
  }
  source = source +
    b"\n" +
    @decay.safe_lower_bound_sigmoid_decay_f32_source(
      head_count=heads,
      head_dimension=dimension,
      lower_bound=plan.delta().log_decay_lower_bound(),
      maximum_rows=rows,
      function_symbol=symbol_prefix + "_7",
    ).source_bytes()
  let epsilon = @literal.canonical_cuda_float_literal(
    plan.normalization_epsilon(),
  )
  let beta = @arithmetic.scalar_expression(
    @precision.RecurrentBlockExpression::Beta.program(),
    ["input[index]"],
  )
  let square = @arithmetic.scalar_expression(
    @precision.RmsExpression::SquareUpdate.program(),
    ["sum", "v"],
  )
  let variance = @arithmetic.scalar_expression(
    @precision.RmsExpression::Variance.program(),
    ["sum", "\{dimension}.0f", epsilon],
  )
  let inverse = @arithmetic.scalar_expression(
    @precision.ReciprocalRootLaw::ReciprocalSqrtFloat32.expression(),
    [variance],
  )
  let output_gate = @arithmetic.scalar_expression(
    @precision.RecurrentBlockExpression::OutputGate.program(),
    ["input[base+k]", "inverse", "weight[k]", "gate[base+k]"],
  )
  let text =
    $|extern "C" __global__ void \{symbol_prefix}_6(const int *counts, const __nv_bfloat16 *input, __nv_bfloat16 *output) {
    $|  const unsigned long long index=(unsigned long long)blockIdx.x*256ULL+threadIdx.x;
    $|  const int rows=counts[3]; if(rows<=0||rows>\{rows}||index>=(unsigned long long)rows*\{heads}ULL) return;
    $|  output[index]=\{beta};
    $|}
    $|extern "C" __global__ void \{symbol_prefix}_14(const int *counts, const __nv_bfloat16 *input, const __nv_bfloat16 *gate, const __nv_bfloat16 *weight, __nv_bfloat16 *output) {
    $|  const int row=blockIdx.x,head=blockIdx.y,lane=threadIdx.x,rows=counts[3];
    $|  if(rows<=0||rows>\{rows}||row>=rows||head>=\{heads}) return;
    $|  const unsigned long long base=((unsigned long long)row*\{heads}ULL+head)*\{dimension}ULL;
    $|  __shared__ float inverse;
    $|  if(lane==0) { float sum=0.0f; for(int k=0;k<\{dimension};++k) { float v=__bfloat162float(input[base+k]); sum=\{square}; } inverse=\{inverse}; }
    $|  __syncthreads();
    $|  for(int k=lane;k<\{dimension};k+=128) { output[base+k]=\{output_gate}; }
    $|}
  {
    plan,
    prefix: symbol_prefix,
    packed_output,
    fused_step,
    source: source + b"\n" + @utf8.encode(text),
    delta,
    convolution,
    input_region,
    matrix_staging,
    matrix_tile_rows,
    matrix_reuse_minimum_inner,
  }
}

///|
pub fn RecurrentBlockCudaSource::projection_launch(
  self : Self,
  input_width : Int32,
  output_width : Int32,
) -> (Int32, Int32) raise {
  let (rows, _, _) = self.plan.delta().capacity()
  if self.plan.projection_law() != ScalarFloat32 {
    let tile = @matrix.MatrixTilePlan::new(
      rows~,
      columns=output_width,
      inner=input_width,
      law=self.plan.projection_law(),
      staging=self.matrix_staging,
      tile_rows=self.matrix_tile_rows,
      tile_columns=1024 / self.matrix_tile_rows,
      minimum_row_reuse_inner=self.matrix_reuse_minimum_inner,
    )
    (tile.tile_count(), 128)
  } else {
    (((rows.to_int64() * output_width.to_int64() + 255L) / 256L).to_int(), 256)
  }
}

///|
pub fn RecurrentBlockCudaSource::plan(
  self : Self,
) -> @precision.RecurrentBlockPrecision {
  self.plan
}

///|
pub fn RecurrentBlockCudaSource::source_bytes(self : Self) -> Bytes {
  self.source
}

///|
pub fn RecurrentBlockCudaSource::delta(
  self : Self,
) -> @delta.RecurrentDeltaCudaSource {
  self.delta
}

///|
pub fn RecurrentBlockCudaSource::convolution(
  self : Self,
) -> @convolution.CausalConvolutionCudaSource {
  self.convolution
}

///|
pub fn RecurrentBlockCudaSource::symbol(self : Self, stage : Int32) -> String {
  if stage == 15 && self.packed_output {
    return self.prefix + "_15_k32"
  }
  self.prefix + "_" + (if stage == 17 { "inputs" } else { stage.to_string() })
}

///|
pub fn RecurrentBlockCudaSource::input_region_tiles(self : Self) -> Int32? {
  self.input_region.map(region => region.tile_count())
}

///|
pub fn RecurrentBlockCudaSource::fused_step_symbol(self : Self) -> String? {
  self.fused_step
}
