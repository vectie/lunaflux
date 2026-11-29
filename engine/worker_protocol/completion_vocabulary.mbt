///|
/// Backend-neutral bounded failure category for one row. Raw device or vendor
/// diagnostics stay behind the worker boundary.
#derive(Debug, Eq)
pub(all) enum WorkerFailure {
  ExecutionFailed
  ResourceUnavailable
  CancelledBeforeExecution
}
