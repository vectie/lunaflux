///|
/// The three engines required by the public comparison protocol.
#derive(Debug, Eq)
pub(all) enum BenchmarkEngine {
  LunaFlux
  Vllm
  Sglang
}

///|
/// The complete workload envelope. A comparison cannot omit a profile where
/// an engine loses or fails.
#derive(Debug, Eq)
pub(all) enum BenchmarkProfile {
  Latency
  Chat
  LongPrefill
  DecodeHeavy
  PrefixRich
  PrefixCold
  Saturation
  Churn
  Mixed
}

///|
/// The terminal outcome of one submitted request. Every raw request event has
/// exactly one outcome, so summaries cannot omit rejected or failed traffic.
#derive(Debug, Eq)
pub(all) enum BenchmarkRequestOutcome {
  Completed
  Rejected
  TimedOut
  Cancelled
  Failed
}

///|
/// Stable, payload-free comparison admission failures.
#derive(Debug, Eq)
pub(all) suberror BenchmarkEvidenceError {
  InvalidDigest
  InvalidEngineIdentity
  InvalidWorkload
  InvalidTrial
  IncorrectOutcomeAccounting
  CorrectnessNotEstablished
  InvalidComparisonShape
  DuplicateTrial
  BiasedEngineOrder
  CanonicalEvidenceTooLarge
  InvalidRequestEvent
  InvalidEventTimestamp
  NonCanonicalEventOrder
  BenchmarkEventLimitExceeded
  SummaryIntegerOverflow
}

///|
fn engine_tag(engine : BenchmarkEngine) -> Int32 {
  match engine {
    LunaFlux => 0
    Vllm => 1
    Sglang => 2
  }
}

///|
fn profile_tag(profile : BenchmarkProfile) -> Int32 {
  match profile {
    Latency => 0
    Chat => 1
    LongPrefill => 2
    DecodeHeavy => 3
    PrefixRich => 4
    PrefixCold => 5
    Saturation => 6
    Churn => 7
    Mixed => 8
  }
}

///|
fn request_outcome_tag(outcome : BenchmarkRequestOutcome) -> Int32 {
  match outcome {
    Completed => 0
    Rejected => 1
    TimedOut => 2
    Cancelled => 3
    Failed => 4
  }
}

///|
fn all_profiles() -> Array[BenchmarkProfile] {
  [
    Latency,
    Chat,
    LongPrefill,
    DecodeHeavy,
    PrefixRich,
    PrefixCold,
    Saturation,
    Churn,
    Mixed,
  ]
}
