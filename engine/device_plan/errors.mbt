///|
/// Identity-bearing startup input that did not match the model plan.
#derive(Debug, Eq)
pub(all) enum IdentitySource {
  WeightContent
  WeightPlan
  WeightNumericSchema
  KernelCatalog
}

///|
/// Fixed startup-planning bound exceeded by otherwise validated input.
#derive(Debug, Eq)
pub(all) enum PlanBound {
  OperationCount
  InputsPerOperation
  TotalInputCount
}

///|
/// Structural rule violated by a resolved device-weight region.
#derive(Debug, Eq)
pub(all) enum WeightRegionRule {
  ReferenceMismatch
  NegativeOffset
  NonPositiveLength
  MisalignedOffset
  NonCanonicalOffset
  EndOverflow
  OutsideArena
  OverlappingPrevious
  ByteLengthMismatch
}

///|
/// Structural rule violated by the complete immutable weight arena.
#derive(Debug, Eq)
pub(all) enum WeightArenaRule {
  NonPositiveSize
  InvalidAlignment
  EmptyRegionSet
  RegionCount
  MaterializedSizeMismatch
  TerminalExtentMismatch
}

///|
/// Exact catalog evidence required by one static semantic operation.
#derive(Debug, Eq)
pub(all) enum KernelBindingRule {
  SemanticVersion
  NumericDigest
  AotEntryPoint
  LegacyNumericDigest
}

///|
/// Structural rule violated by a kernel workspace binding or summary.
#derive(Debug, Eq)
pub(all) enum WorkspaceRule {
  InvalidAlignment
  NegativeSize
  MisalignedSize
  InsufficientForOperation
  ExceedsModelBound
  SummarySize
  SummaryAlignment
}

///|
/// Bounded, payload-safe startup errors for static device planning.
///
/// Payloads contain only semantic identifiers and fixed enums. They never
/// carry file paths, device pointers, raw model data, or vendor diagnostics.
#derive(Debug, Eq)
pub(all) suberror DevicePlanError {
  IdentityMismatch(IdentitySource)
  BoundExceeded(PlanBound)
  InvalidWeightArena(WeightArenaRule)
  MissingLayoutRegion(@plan.TensorRef)
  InvalidLayoutRegion(@plan.TensorRef, WeightRegionRule)
  BindingCountMismatch
  BindingOrderMismatch(@plan.OperationId)
  BindingCapabilityMismatch(@plan.OperationId)
  NumericBindingCountMismatch
  NumericBindingOrderMismatch(@plan.OperationId)
  InvalidKernelBinding(@plan.OperationId, KernelBindingRule)
  MissingWeightRegion(@plan.OperationId, @plan.TensorRef)
  WorkspaceMismatch(@plan.OperationId, WorkspaceRule)
  WorkspaceOverflow(@plan.OperationId)
  WorkspaceSummaryMismatch(WorkspaceRule)
}
