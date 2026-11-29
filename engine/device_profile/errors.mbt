///|
/// Which immutable request-shape invariant failed.
#derive(Debug, Eq)
pub(all) enum ProfileShapeRule {
  NonPositiveBatchRows
  NonPositiveQueryTokens
  BatchExceedsEnvelope
  QueryExceedsEnvelope
  TokenRowOverflow
}

///|
/// Which fact differs between the static execution and memory plans.
#derive(Debug, Eq)
pub(all) enum ProfilePlanRule {
  Identity
  Target
  CatalogVersion
  EmptyOperations
  OperationCount
  OperationOrder
  ActivationCount
  MaximumTokenRows
  FinalOutput
  Workspace
}

///|
/// Which operation or graph invariant cannot be represented by this profile.
#derive(Debug, Eq)
pub(all) enum ProfileOperationRule {
  OutputArity
  OutputOrder
  InputRoles
  ActivationInput
  ActivationInputOrder
  ActivationWidth
  Shape
  MemoryBinding
  Workspace
}

///|
/// Which arena-range invariant failed while deriving an exact view.
#derive(Debug, Eq)
pub(all) enum ProfileRegionRule {
  Missing
  NegativeOffset
  NegativeLength
  EmptyRequiredRegion
  InvalidAlignment
  MisalignedOffset
  LogicalExceedsReserved
  OutsideArena
  IdentifierOverflow
}

///|
/// Payload-safe startup failures for exact device execution profiles.
#derive(Debug, Eq)
pub(all) suberror DeviceProfileError {
  InvalidShape(ProfileShapeRule)
  InvalidPlan(ProfilePlanRule)
  InvalidOperation(@plan.OperationId, ProfileOperationRule)
  InvalidRegion(ProfileRegionId, ProfileRegionRule)
  SizeOverflow(@plan.OperationId)
  TokenSizeOverflow
}
