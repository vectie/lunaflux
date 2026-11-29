///|
/// Scalar storage expected in the decoded safetensors header. Float32 is
/// deliberately distinct from BF16 routing compute policy.
#derive(Debug, Eq)
pub(all) enum Glm53TensorDType {
  BFloat16
  Float32
  Fp8E4M3
}

///|
/// One canonical tensor slot in the exact official checkpoint namespace.
#derive(Debug, Eq)
pub struct Glm53TensorDescriptor {
  priv ordinal : Int32
  priv name : String
  priv dtype : Glm53TensorDType
  priv shape : ReadOnlyArray[Int64]
}

///|
/// Exact ordered GLM tensor namespace, bound to authenticated content and the
/// model-family execution-plan identity.
#derive(Debug, Eq)
pub struct Glm53TensorManifest {
  priv profile : @glm53_spec.Glm53ProfileId
  priv encoding : Glm53WeightEncoding
  priv execution_identity : @spec.ModelIdentity
  priv layout_digest : @spec.PlanDigest
  priv tensors : ReadOnlyArray[Glm53TensorDescriptor]
  priv control_token_ids : ReadOnlyArray[Int32]
}

///|
/// Family-owned decoded safetensors header entry. This preserves F32 and FP8
/// metadata that the v1 BF16-only shared materializer intentionally rejects.
#derive(Debug, Eq)
pub struct Glm53ObservedTensor {
  priv name : String
  priv dtype : Glm53TensorDType
  priv shape : ReadOnlyArray[Int64]
}

///|
/// Immutable startup binding. It grants no payload/materialization authority.
#derive(Debug, Eq)
pub struct Glm53WeightBinding {
  priv execution_identity : @spec.ModelIdentity
  priv layout_digest : @spec.PlanDigest
  priv tensor_count : Int32
}

///|
pub fn Glm53ObservedTensor::new(
  name~ : String,
  dtype~ : Glm53TensorDType,
  shape~ : ArrayView[Int64],
) -> Glm53ObservedTensor {
  { name, dtype, shape: ReadOnlyArray::from_array(shape), }
}

///|
pub fn Glm53TensorDescriptor::ordinal(self : Self) -> Int32 {
  self.ordinal
}

///|
pub fn Glm53TensorDescriptor::name(self : Self) -> String {
  self.name
}

///|
pub fn Glm53TensorDescriptor::dtype(self : Self) -> Glm53TensorDType {
  self.dtype
}

///|
pub fn Glm53TensorDescriptor::shape(self : Self) -> ReadOnlyArray[Int64] {
  self.shape
}

///|
pub fn Glm53TensorManifest::profile(self : Self) -> @glm53_spec.Glm53ProfileId {
  self.profile
}

///|
pub fn Glm53TensorManifest::encoding(self : Self) -> Glm53WeightEncoding {
  self.encoding
}

///|
pub fn Glm53TensorManifest::execution_identity(
  self : Self,
) -> @spec.ModelIdentity {
  self.execution_identity
}

///|
pub fn Glm53TensorManifest::layout_digest(self : Self) -> @spec.PlanDigest {
  self.layout_digest
}

///|
pub fn Glm53TensorManifest::tensor_count(self : Self) -> Int32 {
  self.tensors.length()
}

///|
pub fn Glm53TensorManifest::tensor(
  self : Self,
  ordinal : Int32,
) -> Glm53TensorDescriptor? {
  self.tensors.get(ordinal)
}

///|
pub fn Glm53TensorManifest::control_token_ids(
  self : Self,
) -> ReadOnlyArray[Int32] {
  self.control_token_ids
}

///|
pub fn Glm53WeightBinding::execution_identity(
  self : Self,
) -> @spec.ModelIdentity {
  self.execution_identity
}

///|
pub fn Glm53WeightBinding::layout_digest(self : Self) -> @spec.PlanDigest {
  self.layout_digest
}

///|
pub fn Glm53WeightBinding::tensor_count(self : Self) -> Int32 {
  self.tensor_count
}
