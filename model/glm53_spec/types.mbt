///|
/// The two official GLM-5.3 architecture profiles have different execution
/// semantics and must never be selected by a shared family-name branch.
#derive(Debug, Eq)
pub(all) enum Glm53ProfileId {
  FullText
  FlashMultimodal
}

///|
/// Per-layer attention semantics declared by an exact GLM-5.3 profile.
#derive(Debug, Eq)
pub(all) enum Glm53AttentionKind {
  DeepSeekSparseAttention
  KimiDeltaAttention
}

///|
/// Per-layer feed-forward semantics declared by an exact GLM-5.3 profile.
#derive(Debug, Eq)
pub(all) enum Glm53FeedForwardKind {
  DenseSwiGlu
  RoutedMixtureOfExperts
}

///|
/// Payload-safe profile validation failures.
#derive(Debug, Eq)
pub(all) suberror Glm53SpecError {
  InvalidLayerIndex
}

///|
/// Independently authenticated metadata for the full text-only profile.
#derive(Debug, Eq)
pub struct Glm53FullMetadata {
  priv spec : Glm53FullSpec
  priv content_digest : @spec.ContentDigest
}

///|
/// Independently authenticated metadata for the Flash multimodal profile.
#derive(Debug, Eq)
pub struct Glm53FlashMetadata {
  priv spec : Glm53FlashSpec
  priv content_digest : @spec.ContentDigest
}

///|
pub fn Glm53FullMetadata::from_verified_content(
  spec : Glm53FullSpec,
  content_digest : @spec.ContentDigest,
) -> Glm53FullMetadata {
  { spec, content_digest, }
}

///|
pub fn Glm53FullMetadata::spec(self : Self) -> Glm53FullSpec {
  self.spec
}

///|
pub fn Glm53FullMetadata::content_digest(self : Self) -> @spec.ContentDigest {
  self.content_digest
}

///|
pub fn Glm53FlashMetadata::from_verified_content(
  spec : Glm53FlashSpec,
  content_digest : @spec.ContentDigest,
) -> Glm53FlashMetadata {
  { spec, content_digest, }
}

///|
pub fn Glm53FlashMetadata::spec(self : Self) -> Glm53FlashSpec {
  self.spec
}

///|
pub fn Glm53FlashMetadata::content_digest(self : Self) -> @spec.ContentDigest {
  self.content_digest
}

///|
pub extend Glm53ProfileId with @debug.Debug::{to_repr}

///|
pub extend Glm53ProfileId with Eq::{not_equal, equal}

///|
pub extend Glm53AttentionKind with @debug.Debug::{to_repr}

///|
pub extend Glm53AttentionKind with Eq::{not_equal, equal}

///|
pub extend Glm53FeedForwardKind with @debug.Debug::{to_repr}

///|
pub extend Glm53FeedForwardKind with Eq::{not_equal, equal}

///|
pub extend Glm53SpecError with @debug.Debug::{to_repr}

///|
pub extend Glm53SpecError with Eq::{not_equal, equal}

///|
pub extend Glm53FullMetadata with @debug.Debug::{to_repr}

///|
pub extend Glm53FullMetadata with Eq::{not_equal, equal}

///|
pub extend Glm53FlashMetadata with @debug.Debug::{to_repr}

///|
pub extend Glm53FlashMetadata with Eq::{not_equal, equal}
