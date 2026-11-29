///|
#derive(Debug, Eq)
pub(all) enum ExpertActivationRounding {
  Bf16Stages
  F32Product
}

///|
pub extend ExpertActivationRounding with Eq::{equal, not_equal}

///|
pub extend ExpertActivationRounding with @debug.Debug::{to_repr}

///|
#derive(Debug, Eq)
pub(all) enum ExpertRoutingPlacement {
  AfterDownOutputRound
  BeforeDownInputRound
}

///|
pub extend ExpertRoutingPlacement with Eq::{equal, not_equal}

///|
pub extend ExpertRoutingPlacement with @debug.Debug::{to_repr}

///|
/// A down-projection partial is not an expert output. Collective execution
/// must complete before its output round and routing/publication expression.
#derive(Debug, Eq)
pub(all) enum ExpertDownPublication {
  LocalBFloat16
  ReduceFloat32BeforeRound
}

///|
pub extend ExpertDownPublication with Eq::{equal, not_equal}

///|
pub extend ExpertDownPublication with @debug.Debug::{to_repr}

///|
#derive(Debug, Eq)
pub(all) enum ExpertCombineRounding {
  Float32Combine
  Bf16EachAdd
}

///|
pub extend ExpertCombineRounding with Eq::{equal, not_equal}

///|
pub extend ExpertCombineRounding with @debug.Debug::{to_repr}

///|
/// Immutable selected-expert compute plan. All weight operands are decoded at
/// consumption; BF16 activation/product rounding is explicit. Rank-local
/// contributions default to F32 combination for all-reduce. An explicit BF16
/// each-add mode requires all experts and local down publication.
pub struct ExpertMlpPrecision {
  priv weights : ReadOnlyArray[OperandPlan]
  priv local_experts : ReadOnlyArray[Int32]
  priv expert_map : ReadOnlyArray[Int32]
  priv expert_count : Int32
  priv selected_experts : Int32
  priv maximum_rows : Int32
  priv hidden : Int32
  priv intermediate : Int32
  priv clamp : Double?
  priv activation_rounding : ExpertActivationRounding
  priv routing_placement : ExpertRoutingPlacement
  priv activation_quantization : (QuantizationPlan, QuantizationPlan)?
  priv scaled_dot_law : ScaledDotReductionLaw
  priv dot_law : DenseDotLaw
  priv down_publication : ExpertDownPublication
  priv combine_rounding : ExpertCombineRounding
  priv quantized_bytes : (Int64, Int64)
  priv offsets : ReadOnlyArray[Int64]
  priv stride : Int64
  priv bank_bytes : Int64
  priv intermediate_bytes : Int64
  priv weighted_bytes : Int64
  priv total_bytes : Int64
}

///|
fn expert_checked_mul(a : Int64, b : Int64) -> Int64 raise PrecisionPlanError {
  if a < 0L || b < 0L || (b > 0L && a > 9223372036854775807L / b) {
    raise ArithmeticOverflow
  }
  a * b
}

///|
pub fn ExpertMlpPrecision::new(
  gate~ : OperandPlan,
  up~ : OperandPlan,
  down~ : OperandPlan,
  expert_count~ : Int32,
  local_experts~ : ArrayView[Int32],
  selected_experts~ : Int32,
  maximum_rows~ : Int32,
  clamp? : Double,
  activation_rounding~ : ExpertActivationRounding = Bf16Stages,
  routing_placement~ : ExpertRoutingPlacement = AfterDownOutputRound,
  activation_quantization? : (QuantizationPlan, QuantizationPlan),
  scaled_dot_law~ : ScaledDotReductionLaw = DecodeOperandsFloat32,
  dot_law~ : DenseDotLaw = ScalarFloat32,
  down_publication~ : ExpertDownPublication = LocalBFloat16,
  combine_rounding~ : ExpertCombineRounding = Float32Combine,
  memory_ceiling~ : Int64,
) -> Self raise PrecisionPlanError {
  if memory_ceiling < 0L ||
    expert_count <= 0 ||
    local_experts.is_empty() ||
    local_experts.length() > expert_count ||
    selected_experts <= 0 ||
    selected_experts > expert_count ||
    maximum_rows <= 0 {
    raise IllegalPlacement
  }
  if clamp is Some(limit) && (limit.is_nan() || limit.is_inf() || limit <= 0.0) {
    raise MissingAccuracyContract
  }
  let weights = [gate, up, down]
  if combine_rounding == Bf16EachAdd &&
    (
      local_experts.length() != expert_count ||
      down_publication != LocalBFloat16
    ) {
    raise NoImplementation
  }
  let packed_matrix = scaled_dot_law
    is BlockScaledMatrixFloat32(block_columns=16)
  if scaled_dot_law is BlockScaledMatrixFloat32(..) && !packed_matrix {
    raise NoImplementation
  }
  if packed_matrix {
    guard dot_law == MatrixFloat32 &&
      activation_quantization is Some((input, product)) &&
      weights.all(w => w.representation().format() == NvFp4) &&
      input.operand().representation().format() == NvFp4 &&
      product.operand().representation().format() == NvFp4 else {
      raise NoImplementation
    }
  }
  if down_publication == ReduceFloat32BeforeRound &&
    !packed_matrix &&
    (
      scaled_dot_law != DecodeOperandsFloat32 ||
      activation_quantization is Some(_)
    ) {
    raise NoImplementation
  }
  if dot_law != ScalarFloat32 &&
    !packed_matrix &&
    (
      activation_quantization is Some(_) ||
      scaled_dot_law != DecodeOperandsFloat32
    ) {
    raise NoImplementation
  }
  for weight in weights {
    if weight.role() != Weight ||
      weight.placement() != DecodeInOperandTile ||
      weight.effect() != Pure {
      raise IllegalPlacement
    }
  }
  let (intermediate, hidden) = gate.representation().shape()
  if packed_matrix && (hidden % 64 != 0 || intermediate % 64 != 0) {
    raise NoImplementation
  }
  if scaled_dot_law is UnscaledBlockMatrixFloat32(block_columns~, publication=_) {
    if block_columns <= 0 ||
      hidden % block_columns != 0 ||
      intermediate % block_columns != 0 {
      raise IllegalPlacement
    }
  }
  if up.representation().shape() != (intermediate, hidden) ||
    down.representation().shape() != (hidden, intermediate) {
    raise IllegalPlacement
  }
  let expert_map = Array::make(expert_count, -1)
  for ordinal, expert in local_experts {
    if expert < 0 || expert >= expert_count || expert_map[expert] != -1 {
      raise IllegalPlacement
    }
    expert_map[expert] = ordinal
  }
  let offsets = []
  let mut stride = 0L
  for weight in weights {
    if stride > 9223372036854775792L {
      raise ArithmeticOverflow
    }
    stride = (stride + 15L) / 16L * 16L
    offsets.push(stride)
    let bytes = packed_buffer_layout(weight.representation()).buffer_bytes()
    if bytes > 9223372036854775807L - stride {
      raise ArithmeticOverflow
    }
    stride += bytes
  }
  if stride > 9223372036854775792L {
    raise ArithmeticOverflow
  }
  stride = (stride + 15L) / 16L * 16L
  let bank_bytes = expert_checked_mul(stride, local_experts.length().to_int64())
  let jobs = expert_checked_mul(
    maximum_rows.to_int64(),
    selected_experts.to_int64(),
  )
  let intermediate_bytes = expert_checked_mul(
    expert_checked_mul(jobs, intermediate.to_int64()),
    2L,
  )
  let weighted_bytes = expert_checked_mul(
    expert_checked_mul(jobs, hidden.to_int64()),
    if down_publication == LocalBFloat16 {
      2L
    } else {
      4L
    },
  )
  let row_cells = expert_checked_mul(maximum_rows.to_int64(), hidden.to_int64())
  let quantized_bytes = match activation_quantization {
    None => (0L, 0L)
    Some((input, product)) => {
      if jobs > 2147483647L {
        raise ArithmeticOverflow
      }
      let stages = [input, product]
      let shapes = [(maximum_rows, hidden), (jobs.to_int(), intermediate)]
      for i, stage in stages {
        let operand = stage.operand()
        if operand.role() != Activation ||
          operand.placement() != QuantizeBeforeConsumer ||
          operand.effect() != StepWrite ||
          operand.representation().shape() != shapes[i] {
          raise IllegalPlacement
        }
      }
      (
        packed_buffer_layout(input.operand().representation()).buffer_bytes(),
        packed_buffer_layout(product.operand().representation()).buffer_bytes(),
      )
    }
  }
  let sizes = [
    bank_bytes,
    intermediate_bytes,
    weighted_bytes,
    expert_checked_mul(row_cells, 2L),
    expert_checked_mul(row_cells, 4L),
    expert_checked_mul(jobs, 8L),
    expert_checked_mul(expert_count.to_int64(), 4L),
    20L,
    quantized_bytes.0,
    quantized_bytes.1,
    if activation_quantization is Some(_) {
      4L
    } else {
      0L
    },
  ]
  let mut total_bytes = 0L
  for size in sizes {
    if size > memory_ceiling - total_bytes {
      raise MemoryBudgetExceeded
    }
    total_bytes += size
  }
  {
    weights: ReadOnlyArray::from_array(weights),
    local_experts: ReadOnlyArray::from_array(local_experts),
    expert_map: ReadOnlyArray::from_array(expert_map),
    expert_count,
    selected_experts,
    maximum_rows,
    hidden,
    intermediate,
    clamp,
    activation_rounding,
    routing_placement,
    activation_quantization,
    scaled_dot_law,
    dot_law,
    down_publication,
    combine_rounding,
    quantized_bytes,
    offsets: ReadOnlyArray::from_array(offsets),
    stride,
    bank_bytes,
    intermediate_bytes,
    weighted_bytes,
    total_bytes,
  }
}

///|
pub fn ExpertMlpPrecision::combine_rounding(
  self : Self,
) -> ExpertCombineRounding {
  self.combine_rounding
}

///|
pub fn ExpertMlpPrecision::dot_law(self : Self) -> DenseDotLaw {
  self.dot_law
}

///|
pub fn ExpertMlpPrecision::weights(self : Self) -> ReadOnlyArray[OperandPlan] {
  self.weights
}

///|
pub fn ExpertMlpPrecision::local_experts(self : Self) -> ReadOnlyArray[Int32] {
  self.local_experts
}

///|
pub fn ExpertMlpPrecision::expert_map(self : Self) -> ReadOnlyArray[Int32] {
  self.expert_map
}

///|
pub fn ExpertMlpPrecision::geometry(
  self : Self,
) -> (Int32, Int32, Int32, Int32, Int32) {
  (
    self.maximum_rows,
    self.hidden,
    self.intermediate,
    self.expert_count,
    self.selected_experts,
  )
}

///|
pub fn ExpertMlpPrecision::clamp(self : Self) -> Double? {
  self.clamp
}

///|
pub fn ExpertMlpPrecision::weight_offsets(self : Self) -> ReadOnlyArray[Int64] {
  self.offsets
}

///|
pub fn ExpertMlpPrecision::expert_stride(self : Self) -> Int64 {
  self.stride
}

///|
pub fn ExpertMlpPrecision::bank_bytes(self : Self) -> Int64 {
  self.bank_bytes
}

///|
pub fn ExpertMlpPrecision::workspace_bytes(self : Self) -> (Int64, Int64) {
  (self.intermediate_bytes, self.weighted_bytes)
}

///|
pub fn ExpertMlpPrecision::total_bytes(self : Self) -> Int64 {
  self.total_bytes
}

///|
pub fn ExpertMlpPrecision::activation_rounding(
  self : Self,
) -> ExpertActivationRounding {
  self.activation_rounding
}

///|
pub fn ExpertMlpPrecision::scaled_dot_law(self : Self) -> ScaledDotReductionLaw {
  self.scaled_dot_law
}

///|
pub fn ExpertMlpPrecision::routing_placement(
  self : Self,
) -> ExpertRoutingPlacement {
  self.routing_placement
}

///|
pub fn ExpertMlpPrecision::activation_quantization(
  self : Self,
) -> (QuantizationPlan, QuantizationPlan)? {
  self.activation_quantization
}

///|
pub fn ExpertMlpPrecision::quantized_workspace_bytes(
  self : Self,
) -> (Int64, Int64) {
  self.quantized_bytes
}
