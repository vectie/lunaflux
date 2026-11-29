///|
/// Stable fields used by payload-safe scheduler validation failures.
#derive(Debug, Eq)
pub(all) enum SchedulerField {
  Request
  ModelIdentity
  Deadline
  Context
  RequestCapacity
  WaitingCapacity
  ActiveCapacity
  TerminalNoticeCapacity
  OutputCapacity
  PublicationSequence
  RequestGeneration
  RequestState
  Completion
  CancellationReservation
  PageCapacity
  Plan
}

///|
/// Stable validation categories. No variant contains prompt text or tokens.
#derive(Debug, Eq)
pub(all) enum SchedulerIssue {
  Duplicate
  Mismatch
  Expired
  Overflow
  Exhausted
  OutOfRange
  Unknown
  Stale
  Backpressured
  InvalidTransition
  Unsupported
  NoRunnableWork
  OutOfOrder
}

///|
/// Bounded scheduler failure without request payloads, paths, or backend text.
#derive(Debug, Eq)
pub(all) suberror SchedulerError {
  Invalid(field~ : SchedulerField, issue~ : SchedulerIssue)
  PageAllocator(@page_allocator.PageAllocatorError)
  BlockTable(@block_table.BlockTableError)
  WorkerProtocol(@worker_protocol.WorkerProtocolError)
}

///|
fn invalid(field : SchedulerField, issue : SchedulerIssue) -> SchedulerError {
  Invalid(field~, issue~)
}
