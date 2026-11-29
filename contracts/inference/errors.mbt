///|
/// Public field whose inference-contract value failed validation.
///
/// The vocabulary is intentionally payload-free: errors identify a location
/// and category without retaining request text, stop strings, identifiers, or
/// externally supplied numeric values.
#derive(Debug, Eq)
pub(all) enum ContractField {
  ProtocolVersion
  RequestId
  RequestGeneration
  Limit
  InputToken
  InputText
  LunaTokenStorage
  LunaRequestSemantic
  MaximumNewTokens
  ContextCeiling
  Temperature
  TopK
  TopP
  SamplingSeed
  StopToken
  StopString
  DeadlineBudget
  CacheScope
  TraceCorrelation
  DecodedDelta
  TokenPosition
  UsageInput
  UsageCachedInput
  UsageOutput
  PublicErrorCode
}

///|
/// Payload-safe category of an inference-contract validation failure.
#derive(Debug, Eq)
pub(all) enum ContractIssue {
  Empty
  TooLong
  TooMany
  InvalidFormat
  OutOfRange
  Duplicate
  NonFinite
  NotMonotonic
  Inconsistent
  Unsupported
  LunaStorageBusy
  LunaStorageStale
  LunaStorageLifecycle
}

///|
/// Bounded public inference-contract failure.
///
/// `index` is a collection position, or zero for a scalar field. No variant
/// carries an offending value or raw request payload.
#derive(Debug, Eq)
pub(all) suberror InferenceContractError {
  Invalid(field~ : ContractField, issue~ : ContractIssue, index~ : Int32)
}

///|
fn invalid(
  field : ContractField,
  issue : ContractIssue,
  index : Int32,
) -> InferenceContractError {
  Invalid(field~, issue~, index~)
}

///|
pub extend ContractField with @debug.Debug::{to_repr}

///|
pub extend ContractField with Eq::{not_equal, equal}

///|
pub extend ContractIssue with @debug.Debug::{to_repr}

///|
pub extend ContractIssue with Eq::{not_equal, equal}

///|
pub extend InferenceContractError with @debug.Debug::{to_repr}

///|
pub extend InferenceContractError with Eq::{not_equal, equal}
