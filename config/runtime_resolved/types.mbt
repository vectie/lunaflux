///|
/// Cross-component startup relations checked by runtime capacity resolution.
#derive(Debug, Eq)
pub(all) enum RuntimeCapacityRule {
  EmergencyReserveWithinPhysicalPages
  ContextFitsBlockTable
  TotalRequestSlots
  WorkerTokenBudget
  WorkerPlanRows
  WorkerPrefillRows
  WorkerDecodeRows
  WorkerCompletionSlots
  WorkerSequenceTokens
  WorkerPlanPages
  RecomputeHistoryCapacity
  WorkerTokenIdRange
  OutputEventCapacity
  ModelBatchRows
  PageAllocatorLimits
  BlockTableLimits
  PrefixIndexLimits
  GraphMemoryEvidence
  GraphMemoryCeiling
  DeviceMemoryUpperBound
}

///|
/// Payload-safe startup failure. The rule names only bounded configuration
/// categories; it contains no model path, request data, or device details.
#derive(Debug, Eq)
pub(all) suberror RuntimeCapacityError {
  Invalid(RuntimeCapacityRule)
}

///|
/// Stable subjects for derived startup-capacity explanations.
#derive(Debug, Eq)
pub(all) enum RuntimeCapacitySubject {
  ContextPagesPerRequest
  TotalRequestSlots
  MaxRowsPerStep
  WorkerPageTableCells
  RecomputeHistoryCells
  PlanBufferCount
  PageGenerationLimit
  BlockTableGenerationLimit
}

///|
/// Stable reasons for deterministic startup-capacity decisions.
#derive(Debug, Eq)
pub(all) enum RuntimeCapacityReason {
  CeilingDivision
  CombinedConfiguredCapacity
  MinimumOfActiveAndTokenBudget
  RowsTimesContextPages
  MinimumOfRowAndPhysicalReferenceBounds
  RequestSlotsTimesMaximumGeneratedTokens
  FixedDoubleBuffer
  OwnerMaximumGenerationDefault
}

///|
/// One bounded explanation for a derived startup capacity.
#derive(Debug, Eq)
pub struct RuntimeCapacityDecision {
  subject : RuntimeCapacitySubject
  reason : RuntimeCapacityReason
}

///|
/// Immutable startup-only materialization of scheduler, cache, model-shape,
/// worker-protocol, and host KV metadata capacity relations.
///
/// It deliberately contains no device KV byte count, kernel support claim, or
/// live mutable runtime state.
#derive(Debug, Eq)
pub struct ResolvedRuntimeCapacity {
  priv tokens_per_page : Int32
  priv total_page_count : Int32
  priv context_pages_per_request : Int32
  priv block_table_pages_per_request : Int32
  priv max_active_requests : Int32
  priv max_waiting_requests : Int32
  priv total_request_slots : Int32
  priv step_token_budget : Int32
  priv prefill_chunk_tokens : Int32
  priv emergency_decode_page_reserve : Int32
  priv waiting_age_threshold_steps : Int32
  priv output_event_capacity : Int32
  priv max_rows_per_step : Int32
  priv required_worker_page_table_cells : Int32
  priv maximum_generated_tokens_per_request : Int32
  priv required_recompute_history_cells : Int32
  priv model_max_batch_rows : Int32
  priv model_max_sequence_tokens : Int32
  priv worker_max_prefill_rows : Int32
  priv worker_max_decode_rows : Int32
  priv worker_max_plan_rows : Int32
  priv worker_max_plan_tokens : Int32
  priv worker_max_plan_pages : Int32
  priv worker_max_capabilities : Int32
  priv worker_max_completion_slots : Int32
  priv worker_max_sequence_tokens : Int32
  priv worker_max_token_id : Int32
  priv page_allocator_limits : @page_allocator.PageAllocatorLimits
  priv block_table_limits : @block_table.BlockTableLimits
  priv prefix_index_limits : @radix.PrefixIndexLimits?
  priv prefix_layout : @radix.PrefixLayout
  priv decisions : ReadOnlyArray[RuntimeCapacityDecision]
}

///|
/// Stable availability of authenticated CUDA-graph memory accounting.
#derive(Debug, Eq)
pub(all) enum RuntimeGraphMemoryAvailability {
  GraphAccountingAbsent
  GraphAccountingUnsupported
  GraphAccountingBounded
}

///|
/// Opaque startup resolution of arena reservations and an authenticated
/// CUDA-graph declared upper bound.
///
/// The arena total contains weight, activation/workspace, and persistent KV
/// exactly once. The graph-aware startup upper bound exists only when capture
/// metadata and a positive v2 descriptor ceiling were both admitted. An
/// eager-only v1 descriptor never projects an inert future graph bound.
#derive(Debug, Eq)
pub struct ResolvedGraphMemoryCapacity {
  priv availability : RuntimeGraphMemoryAvailability
  priv arena_reserved_total_bytes : Int64
  priv declared_upper_bound_bytes : Int64?
  priv declared_alignment_bytes : Int64?
  priv descriptor_ceiling_bytes : Int64?
  priv device_startup_upper_bound_bytes : Int64?
}
