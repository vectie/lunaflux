///|
/// Dimension whose value violated the dense Llama model contract.
#derive(Debug, Eq)
pub(all) enum ModelDimension {
  BatchRows
  Vocabulary
  Hidden
  Intermediate
  LayerCount
  AttentionHeadCount
  KvHeadCount
  ContextLength
}

///|
/// Relationship between otherwise positive dimensions that was invalid.
#derive(Debug, Eq)
pub(all) enum HeadRelationship {
  HiddenNotDivisibleByAttentionHeads
  AttentionHeadsNotDivisibleByKvHeads
  KvHeadsExceedAttentionHeads
  HeadDimensionMismatch
}

///|
/// Bounded, payload-safe model metadata validation failures.
///
/// No constructor carries paths, raw configuration text, or untrusted values.
#derive(Debug, Eq)
pub(all) suberror ModelSpecError {
  InvalidDimension(ModelDimension)
  InvalidHeadRelationship(HeadRelationship)
  InvalidRopeTheta
  InvalidRmsNormEpsilon
  UnsupportedWeightDType
  UnsupportedKvDType
  UnknownDType
  InvalidDigest
}

///|
pub extend ModelDimension with @debug.Debug::{to_repr}

///|
pub extend ModelDimension with Eq::{not_equal, equal}

///|
pub extend HeadRelationship with @debug.Debug::{to_repr}

///|
pub extend HeadRelationship with Eq::{not_equal, equal}

///|
pub extend ModelSpecError with @debug.Debug::{to_repr}

///|
pub extend ModelSpecError with Eq::{not_equal, equal}
