///|
/// Exact resident-chain counter contracts. Both count all controller edges;
/// pipelining changes the overhead, never the reported elapsed measurement.
#derive(Eq, Debug, ToJson)
pub enum ChainTiming {
  DirectLaunch
  RegisteredLaunchAndStatistics
}

///|
/// Detect once from a completed qualification/warm-up launch and require the
/// same contract for subsequent launches owned by this transport connection.
/// No device read or allocation is added to successful token execution.
pub fn LaunchOwner::observe_chain_cycles(
  self : Self,
  core : UInt64,
  loader : UInt64,
  elapsed : UInt32,
  segments : UInt32,
) -> Unit raise AdapterError {
  errdefer self.invalidate()
  if self.pending || self.poisoned || self.count == 0U {
    raise InvalidState
  }
  if segments != (self.count + 2047U) / 2048U || core == 0UL || loader == 0UL {
    raise LaunchMismatch
  }
  let total = elapsed.to_uint64()
  // Subtract only after bounds checks: wrapped counters cannot certify a run.
  if core > total || loader > total - core {
    raise LaunchMismatch
  }
  let overhead = total - core - loader
  let timing = if overhead == segments.to_uint64() {
    DirectLaunch
  } else if overhead == 2UL * segments.to_uint64() + 1UL {
    RegisteredLaunchAndStatistics
  } else {
    raise LaunchMismatch
  }
  match self.chain_timing {
    None => self.chain_timing = Some(timing)
    Some(previous) => if timing != previous { raise LaunchMismatch }
  }
}

///|
pub fn LaunchOwner::chain_timing(self : Self) -> ChainTiming? {
  self.chain_timing
}
