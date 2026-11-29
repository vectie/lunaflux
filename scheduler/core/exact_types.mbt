///|
#derive(Debug, Eq)
#valtype
pub(all) enum ExactDeadlineResult {
  ExactDeadlinePending
  ExactDeadlineExpired(@inference.RequestGeneration)
  ExactDeadlineNaturalTerminal
}

///|
/// Exact result of device-state invalidation for one authenticated request.
#derive(Debug, Eq)
#valtype
pub(all) enum ExactDeviceInvalidation {
  ExactDeviceNoChange
  ExactDeviceInvalidated(Int32, @inference.RequestGeneration)
  ExactDeviceAlreadyTerminal(@inference.RequestGeneration)
}

///|
/// Exact one-request instance-loss retirement result.
#derive(Debug, Eq)
#valtype
pub(all) enum ExactInstanceLossDrain {
  ExactLossRemaining(Int32, @inference.RequestGeneration)
  ExactLossComplete(@inference.RequestGeneration)
}
