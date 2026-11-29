///|
/// Backend-neutral placement selected for one request row.
#derive(Debug, Eq)
pub(all) enum SamplingRoute {
  DeviceGreedy
  DeviceRestrictiveTopK
  HostCanonical
}

///|
pub extend SamplingRoute with @moonbitlang/core/debug.Debug::{to_repr}

///|
pub extend SamplingRoute with Eq::{not_equal, equal}

///|
/// Stable row-parameter ABI fields. Backends choose the physical encoding.
#derive(Debug, Eq)
pub(all) enum SamplingParameterField {
  Mode
  TopK
  Temperature
  TopP
  Seed
  SampleIndex
  Flags
}

///|
pub extend SamplingParameterField with @moonbitlang/core/debug.Debug::{to_repr}

///|
pub extend SamplingParameterField with Eq::{not_equal, equal}

///|
/// Failure dimensions for startup-only sampling strategy construction.
#derive(Debug, Eq)
pub(all) enum SamplingStrategyRule {
  Shape
  CandidateBound
  Workspace
  Parameters
}

///|
pub extend SamplingStrategyRule with @moonbitlang/core/debug.Debug::{to_repr}

///|
pub extend SamplingStrategyRule with Eq::{not_equal, equal}

///|
#derive(Debug, Eq)
pub(all) suberror SamplingStrategyError {
  InvalidSamplingStrategy(SamplingStrategyRule)
}

///|
pub extend SamplingStrategyError with @moonbitlang/core/debug.Debug::{to_repr}

///|
pub extend SamplingStrategyError with Eq::{not_equal, equal}

///|
/// Bounded device strategy for temperature/top-k/top-p selection.
///
/// The device route is deliberately restrictive-top-k: the canonical order is
/// descending finite logit then ascending token ID, temperature softmax is
/// evaluated over the first `top_k` entries, and top-p retains the smallest
/// prefix reaching the requested probability. A request without top-k uses the
/// existing full-vocabulary host route, preserving its established semantics.
#derive(Debug, Eq)
pub struct SamplingDevicePlan {
  priv maximum_rows : Int32
  priv vocabulary_size : Int32
  priv maximum_top_k : Int32
  priv parameter_row_bytes : Int64
  priv result_row_bytes : Int64
  priv candidate_token_offset_bytes : Int64
  priv candidate_weight_offset_bytes : Int64
  priv workspace_bytes : Int64
}

///|
pub extend SamplingDevicePlan with @moonbitlang/core/debug.Debug::{to_repr}

///|
pub extend SamplingDevicePlan with Eq::{not_equal, equal}
