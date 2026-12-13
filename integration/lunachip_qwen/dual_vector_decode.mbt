///|
/// Startup-only two-position target verification plan. The second input is a
/// proposal, not committed history. Requires DUV1 and the row512 weight layout.
/// Each position keeps its original causal attention extent and RoPE table.
pub struct DualVectorDecode {
  priv first : DecodeStep
  priv second : DecodeStep
  priv program : @device.PreparedProgram
  priv shared_load : Bool
  priv gemv_rows2 : Bool
}

///|
pub fn prepare_dual_vector_decode(
  device : @device.DeviceContract,
  layout : @layout.Layout,
  position : Int32,
  weights : AdaptiveWeightPlan,
  fused_swiglu~ : Bool = true,
  shared_load~ : Bool = false,
  gemv_rows2~ : Bool = false,
) -> DualVectorDecode raise DecodeError {
  if !weights.uses_dual_vector_layout() ||
    position < 0 ||
    position + 1 >= layout.context() {
    raise InvalidLayout
  }
  let first = prepare_decode_step(
    device,
    layout,
    position,
    resident=true,
    fused_swiglu~,
    lossless_e14=true,
    context16=true,
    contiguous_weights=true,
    subtile_weights=true,
    adaptive_weights=Some(weights),
  )
  let second = prepare_decode_step(
    device,
    layout,
    position + 1,
    resident=true,
    second_embedding=true,
    fused_swiglu~,
    lossless_e14=true,
    context16=true,
    contiguous_weights=true,
    subtile_weights=true,
    adaptive_weights=Some(weights),
  )
  let program = @device.PreparedProgram::pair_contexts(
    first.program(0).unwrap(),
    second.program(0).unwrap(),
    shared_load~,
    gemv_rows2~,
  ) catch {
    e => raise Device(e)
  }
  { first, second, program, shared_load, gemv_rows2, }
}

///|
pub fn DualVectorDecode::first(self : Self) -> DecodeStep {
  self.first
}

///|
pub fn DualVectorDecode::second(self : Self) -> DecodeStep {
  self.second
}

///|
pub fn DualVectorDecode::program(self : Self) -> @device.PreparedProgram {
  self.program
}

///|
pub fn DualVectorDecode::uses_shared_load(self : Self) -> Bool {
  self.shared_load
}

///|
pub fn DualVectorDecode::uses_gemv_rows2(self : Self) -> Bool {
  self.gemv_rows2
}
