///|
/// Public dimensions whose configured bounds are checked at startup.
#derive(Debug, Eq)
pub(all) enum ProtocolLimit {
  PrefillRows
  DecodeRows
  PlanRows
  PlanTokens
  PlanPages
  Capabilities
  CompletionSlots
  SequenceTokens
  TokenId
}

///|
/// Monotonic identities carried across the scheduler/worker boundary.
#derive(Debug, Eq)
pub(all) enum ProtocolIdentity {
  PlanSequenceIdentity
  ModelPlanGenerationIdentity
  PlanBufferEpochIdentity
  PlanRowDraftEpochIdentity
  PlanBuildCheckpointEpochIdentity
  CompletionBufferEpochIdentity
}

///|
/// Lifecycle of one reusable schedule-plan buffer. The scheduler owns the
/// mutable buffer; workers receive only authenticated submitted handles.
#derive(Debug, Eq)
pub(all) enum PlanBufferState {
  Writable
  Submitted
  Retired
}

///|
/// Lifecycle of one reusable worker-to-scheduler completion buffer.
#derive(Debug, Eq)
pub(all) enum CompletionBufferState {
  CompletionWritable
  CompletionSubmitted
  Consumed
}

///|
/// Immutable flattened tables addressed by row views.
#derive(Debug, Eq)
pub(all) enum ProtocolTable {
  Tokens
  Pages
  Capabilities
}

///|
/// Worker row categories. The integer in an error is always bounded by the
/// corresponding configured row count.
#derive(Debug, Eq)
pub(all) enum WorkerRowKind {
  Prefill
  Decode
}

///|
/// Startup recipe validation rules. These categories contain no model or
/// backend data.
#derive(Debug, Eq)
pub(all) enum CapabilityRecipeRule {
  EmptyCapabilityRecipe
}

///|
/// Exact row validation rules. These names contain no prompt, path, device,
/// model-family, or backend data.
#derive(Debug, Eq)
pub(all) enum RowRule {
  EmptyRange
  NegativeRangeStart
  RangeOverflow
  RangeOutsideTable
  NonContiguousRange
  InvalidSequencePosition
  InvalidSampleIndex
  DuplicateRequest
  DuplicateCompletionSlot
  InvalidRowOrder
}

///|
/// Payload-safe scheduling-protocol failures.
#derive(Debug, Eq)
pub(all) suberror WorkerProtocolError {
  InvalidLimit(ProtocolLimit)
  InvalidIdentity(ProtocolIdentity)
  IdentityOverflow(ProtocolIdentity)
  EmptyPlan
  BoundExceeded(ProtocolLimit)
  TokenBudgetMismatch
  InvalidToken(index~ : Int32)
  InvalidCapabilityRecipe(CapabilityRecipeRule)
  InvalidCompletionSlot
  InvalidCompletionToken(slot~ : Int32)
  InvalidView(table~ : ProtocolTable, rule~ : RowRule)
  InvalidRowDescriptor(kind~ : WorkerRowKind, rule~ : RowRule)
  InvalidRow(kind~ : WorkerRowKind, index~ : Int32, rule~ : RowRule)
  IncompleteTable(ProtocolTable)
  CompletionCountMismatch
  DuplicateCompletionSlot(index~ : Int32)
  UnknownCompletionSlot(index~ : Int32)
  CompletionIdentityMismatch(index~ : Int32)
  CompletionKindMismatch(index~ : Int32)
  CompletionTokenCountMismatch(index~ : Int32)
  StalePlanSequence
  StaleModelPlanGeneration
  InvalidPlanBufferState(expected~ : PlanBufferState, actual~ : PlanBufferState)
  PlanBufferMismatch
  StalePlanBufferEpoch
  PlanBufferStorageFailure
  PlanRowDraftAlreadyOpen
  PlanRowDraftNotOpen
  PlanRowDraftMismatch
  StalePlanRowDraftEpoch
  PlanBuildCheckpointMismatch
  StalePlanBuildCheckpointEpoch
  InvalidCompletionBufferState(
    expected~ : CompletionBufferState,
    actual~ : CompletionBufferState,
  )
  CompletionWriterAlreadyOpen
  CompletionWriterNotOpen
  CompletionBufferMismatch
  StaleCompletionBufferEpoch
}
