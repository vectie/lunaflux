///|
/// Exact invariant audited at the Phase-5 sampling ownership boundary.
#derive(Debug, Eq)
pub(all) enum SamplingBoundaryRule {
  FinalOutputProducer
  FinalOutputKind
  FinalOutputShape
  FinalOutputDtype
  VocabularySize
  MaximumRows
  ArtifactLimits
  ArtifactTarget
  ArtifactSource
  ArtifactRecipe
  ArtifactModule
  ArtifactDigest
  ArtifactReceipt
  ArtifactDeterminism
  DeviceSamplingPlan
  DeviceSamplingParameters
}

///|
/// Payload-free failure from sampling-boundary admission.
#derive(Debug, Eq)
pub(all) suberror SamplingBoundaryError {
  Invalid(SamplingBoundaryRule)
  Unsupported(SamplingBoundaryRule)
  SizeOverflow(SamplingBoundaryRule)
  Mismatch(SamplingBoundaryRule)
  LimitExceeded(SamplingBoundaryRule)
}
