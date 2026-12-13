///|
/// TV31 qualification plan with one immutable causal decode step per lane.
pub struct TripleVectorDecode {
  priv steps : ReadOnlyArray[DecodeStep]
  priv program : @device.PreparedProgram
}

///|
pub fn prepare_triple_vector_decode(
  device : @device.DeviceContract,
  layout : @layout.Layout,
  position : Int32,
  weights : AdaptiveWeightPlan,
  logits_overlap~ : Bool = false,
) -> TripleVectorDecode raise DecodeError {
  if !weights.uses_dual_vector_layout() ||
    !weights.uses_stream512() ||
    position < 0 ||
    position > layout.context() - 3 {
    raise InvalidLayout
  }
  let steps = Array::makei(3, c => {
    prepare_decode_step(
      device,
      layout,
      position + c,
      resident=true,
      logits_overlap~,
      second_embedding=c == 1,
      third_embedding=c == 2,
      fused_swiglu=true,
      lossless_e14=true,
      context16=true,
      contiguous_weights=true,
      subtile_weights=true,
      adaptive_weights=Some(weights),
    )
  })
  let program = @device.PreparedProgram::triple_contexts(
    steps[0].program(0).unwrap(),
    steps[1].program(0).unwrap(),
    steps[2].program(0).unwrap(),
  ) catch {
    e => raise Device(e)
  }
  { steps: ReadOnlyArray::from_array(steps), program, }
}

///|
pub fn TripleVectorDecode::step(self : Self, lane : Int32) -> DecodeStep? {
  if lane < 0 || lane >= 3 {
    None
  } else {
    Some(self.steps[lane])
  }
}

///|
pub fn TripleVectorDecode::program(self : Self) -> @device.PreparedProgram {
  self.program
}
