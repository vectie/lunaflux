///|
/// Stable reasons a validated safetensors manifest cannot bind to a dense
/// Llama plan.
#derive(Debug, Eq)
pub(all) suberror LlamaWeightsError {
  ModelContentMismatch
  ModelPlanMismatch
  TensorCountMismatch(expected~ : Int32, actual~ : Int32)
  MissingTensor(reference~ : Int32)
  ShapeRankMismatch(reference~ : Int32)
  ShapeDimensionMismatch(reference~ : Int32, axis~ : Int32)
}

///|
/// One immutable mapping from a semantic model-plan tensor reference to
/// validated safetensors metadata.
#derive(Debug, Eq)
pub struct TensorBinding {
  priv reference : @plan.TensorRef
  priv tensor : @safetensors.TensorMetadata
}

///|
/// Complete ordered weight mapping for one immutable dense Llama model.
#derive(Debug, Eq)
pub struct LlamaWeightBindings {
  priv identity : @spec.ModelIdentity
  priv bindings : ReadOnlyArray[TensorBinding]
  priv materialized_bytes : Int64
}

///|
pub fn TensorBinding::reference(self : TensorBinding) -> @plan.TensorRef {
  self.reference
}

///|
pub fn TensorBinding::tensor(
  self : TensorBinding,
) -> @safetensors.TensorMetadata {
  self.tensor
}

///|
pub fn LlamaWeightBindings::identity(
  self : LlamaWeightBindings,
) -> @spec.ModelIdentity {
  self.identity
}

///|
pub fn LlamaWeightBindings::length(self : LlamaWeightBindings) -> Int32 {
  self.bindings.length()
}

///|
pub fn LlamaWeightBindings::binding(
  self : LlamaWeightBindings,
  reference : @plan.TensorRef,
) -> TensorBinding? {
  self.bindings.get(reference.as_int())
}

///|
pub fn LlamaWeightBindings::materialized_bytes(
  self : LlamaWeightBindings,
) -> Int64 {
  self.materialized_bytes
}
