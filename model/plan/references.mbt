///|
/// Stable position of an operation in an ordered model plan.
#derive(Debug, Eq)
pub struct OperationId {
  priv value : Int32
}

///|
/// Stable reference to model data materialized by a later loader phase.
///
/// The reference is semantic plan data. It is not a tensor, allocation,
/// address, file offset, or device handle.
#derive(Debug, Eq)
pub struct TensorRef {
  priv value : Int32
}

///|
/// Typed reference to a scale entry in the same generic tensor table.
#derive(Debug, Eq)
pub struct ScaleTensorRef {
  priv tensor : TensorRef
}

///|
/// Typed reference to a zero-point entry in the same generic tensor table.
#derive(Debug, Eq)
pub struct ZeroPointTensorRef {
  priv tensor : TensorRef
}

///|
/// Typed reference to a codebook entry in the same generic tensor table.
#derive(Debug, Eq)
pub struct CodebookTensorRef {
  priv tensor : TensorRef
}

///|
/// Stable reference to an intermediate value produced by an earlier operation.
#derive(Debug, Eq)
pub struct ActivationRef {
  priv value : Int32
}

///|
/// Stable semantic decoder-layer identity for persistent KV ownership.
///
/// This is neither an operation position nor a device byte offset. Model-plan
/// validation binds the complete ordered attention graph to the cache geometry
/// so later planners never recover a layer by counting operations.
#derive(Debug, Eq)
pub struct KvLayerId {
  priv value : Int32
}

///|
/// Architecture-neutral external input vocabulary for model plans.
#derive(Debug, Eq)
pub(all) enum ModelInputRef {
  TokenIds
}

///|
/// Value consumed by a semantic operation.
#derive(Debug, Eq)
pub(all) enum ValueRef {
  ModelInput(ModelInputRef)
  Tensor(TensorRef)
  Activation(ActivationRef)
}

///|
/// Architecture-neutral live inputs required by cached attention execution.
///
/// `StepCounts` is the scalar bundle containing at least the live query-row,
/// query-token, and page-table-entry counts. Those values bound every packed
/// offset and payload read; its concrete element layout remains execution-owned.
///
/// Query and page-table offsets use packed row boundaries. Concrete element
/// widths, device allocations, transfer layouts, and kernel ABI positions are
/// selected by later execution packages.
#derive(Debug, Eq)
pub(all) enum OperationRuntimeInput {
  StepCounts
  QueryPositions
  QueryRowOffsets
  SequenceLengths
  PageTableOffsets
  PageTablePageIndices
}

///|
/// Explicit persistent-state effect of one semantic operation.
#derive(Debug, Eq)
pub(all) enum PersistentStateAccess {
  NoPersistentState
  KvCacheReadWrite(KvLayerId)
}

///|
/// Stable integer identity for a semantic kernel capability.
///
/// IDs identify behavior, never a vendor API or a concrete kernel artifact.
#derive(Debug, Eq)
pub struct KernelCapabilityId {
  priv value : Int32
}

///|
pub fn OperationId::new(value : Int32) -> OperationId raise PlanValidationError {
  if value < 0 {
    raise InvalidIdentifier(Operation)
  }
  { value, }
}

///|
pub fn OperationId::as_int(self : OperationId) -> Int32 {
  self.value
}

///|
pub fn TensorRef::new(value : Int32) -> TensorRef raise PlanValidationError {
  if value < 0 {
    raise InvalidIdentifier(Tensor)
  }
  { value, }
}

///|
pub fn TensorRef::as_int(self : TensorRef) -> Int32 {
  self.value
}

///|
pub fn ScaleTensorRef::new(tensor : TensorRef) -> ScaleTensorRef {
  { tensor, }
}

///|
pub fn ScaleTensorRef::tensor(self : ScaleTensorRef) -> TensorRef {
  self.tensor
}

///|
pub fn ZeroPointTensorRef::new(tensor : TensorRef) -> ZeroPointTensorRef {
  { tensor, }
}

///|
pub fn ZeroPointTensorRef::tensor(self : ZeroPointTensorRef) -> TensorRef {
  self.tensor
}

///|
pub fn CodebookTensorRef::new(tensor : TensorRef) -> CodebookTensorRef {
  { tensor, }
}

///|
pub fn CodebookTensorRef::tensor(self : CodebookTensorRef) -> TensorRef {
  self.tensor
}

///|
pub fn ActivationRef::new(
  value : Int32,
) -> ActivationRef raise PlanValidationError {
  if value < 0 {
    raise InvalidIdentifier(Activation)
  }
  { value, }
}

///|
pub fn ActivationRef::as_int(self : ActivationRef) -> Int32 {
  self.value
}

///|
pub fn KvLayerId::new(value : Int32) -> KvLayerId raise PlanValidationError {
  if value < 0 {
    raise InvalidIdentifier(KvLayer)
  }
  { value, }
}

///|
pub fn KvLayerId::as_int(self : KvLayerId) -> Int32 {
  self.value
}

///|
pub fn KernelCapabilityId::from_stable_int(
  value : Int32,
) -> KernelCapabilityId raise PlanValidationError {
  if value <= 0 {
    raise InvalidIdentifier(KernelCapability)
  }
  { value, }
}

///|
pub fn KernelCapabilityId::as_int(self : KernelCapabilityId) -> Int32 {
  self.value
}

///|
/// Semantic capability 1: gather model-width rows from an embedding table.
pub fn KernelCapabilityId::embedding_lookup() -> KernelCapabilityId {
  { value: 1, }
}

///|
/// Semantic capability 2: root-mean-square normalization.
pub fn KernelCapabilityId::rms_norm() -> KernelCapabilityId {
  { value: 2, }
}

///|
/// Semantic capability 3: query, key, and value projection.
pub fn KernelCapabilityId::qkv_projection() -> KernelCapabilityId {
  { value: 3, }
}

///|
/// Semantic capability 4: rotary position transformation.
pub fn KernelCapabilityId::rotary_embedding() -> KernelCapabilityId {
  { value: 4, }
}

///|
/// Semantic capability 5: causal grouped-query attention.
pub fn KernelCapabilityId::causal_attention() -> KernelCapabilityId {
  { value: 5, }
}

///|
/// Semantic capability 6: dense matrix projection.
pub fn KernelCapabilityId::dense_projection() -> KernelCapabilityId {
  { value: 6, }
}

///|
/// Semantic capability 7: elementwise residual addition.
pub fn KernelCapabilityId::residual_add() -> KernelCapabilityId {
  { value: 7, }
}

///|
/// Semantic capability 8: gated feed-forward transformation.
pub fn KernelCapabilityId::gated_mlp() -> KernelCapabilityId {
  { value: 8, }
}

///|
/// Semantic capability 9: RoPE using explicit per-query positions.
pub fn KernelCapabilityId::positioned_rotary_embedding() -> KernelCapabilityId {
  { value: 9, }
}

///|
/// Semantic capability 10: paged causal attention with persistent KV update.
pub fn KernelCapabilityId::paged_causal_attention() -> KernelCapabilityId {
  { value: 10, }
}

///|
/// Semantic capability 11: per-head query/key RMS normalization over one
/// packed QKV activation.
pub fn KernelCapabilityId::qk_rms_norm() -> KernelCapabilityId {
  { value: 11, }
}

///|
pub extend OperationId with @debug.Debug::{to_repr}

///|
pub extend OperationId with Eq::{not_equal, equal}

///|
pub extend TensorRef with @debug.Debug::{to_repr}

///|
pub extend TensorRef with Eq::{not_equal, equal}

///|
pub extend ScaleTensorRef with @debug.Debug::{to_repr}

///|
pub extend ScaleTensorRef with Eq::{not_equal, equal}

///|
pub extend ZeroPointTensorRef with @debug.Debug::{to_repr}

///|
pub extend ZeroPointTensorRef with Eq::{not_equal, equal}

///|
pub extend CodebookTensorRef with @debug.Debug::{to_repr}

///|
pub extend CodebookTensorRef with Eq::{not_equal, equal}

///|
pub extend ActivationRef with @debug.Debug::{to_repr}

///|
pub extend ActivationRef with Eq::{not_equal, equal}

///|
pub extend KvLayerId with @debug.Debug::{to_repr}

///|
pub extend KvLayerId with Eq::{not_equal, equal}

///|
pub extend ModelInputRef with @debug.Debug::{to_repr}

///|
pub extend ModelInputRef with Eq::{not_equal, equal}

///|
pub extend ValueRef with @debug.Debug::{to_repr}

///|
pub extend ValueRef with Eq::{not_equal, equal}

///|
pub extend OperationRuntimeInput with @debug.Debug::{to_repr}

///|
pub extend OperationRuntimeInput with Eq::{not_equal, equal}

///|
pub extend PersistentStateAccess with @debug.Debug::{to_repr}

///|
pub extend PersistentStateAccess with Eq::{not_equal, equal}

///|
pub extend KernelCapabilityId with @debug.Debug::{to_repr}

///|
pub extend KernelCapabilityId with Eq::{not_equal, equal}
