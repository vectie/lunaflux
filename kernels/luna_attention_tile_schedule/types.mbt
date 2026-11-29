///|
#derive(Debug, Eq)
pub(all) enum AttentionIterationKind {
  AttentionParallelMap
  AttentionSequentialFold
  AttentionAssociativeFold
  AttentionVectorMap
}

///|
#derive(Debug, Eq)
pub(all) enum AttentionIterationAxis {
  AttentionQueryRowAxis
  AttentionQueryHeadAxis
  AttentionKeyValuePartitionAxis
  AttentionKeyValueAxis
  AttentionSoftmaxPartitionAxis
  AttentionHeadColumnAxis
}

///|
/// A functional loop combinator. It describes iteration semantics without
/// assigning CUDA blocks, HIP workgroups, CPU threads, or vendor instructions.
#derive(Debug, Eq)
pub struct AttentionLoopCombinator {
  priv kind : AttentionIterationKind
  priv axis : AttentionIterationAxis
  priv extent : Int32
  priv tile : Int32
}

///|
#derive(Debug, Eq, Hash)
pub struct AttentionTileScheduleDigest(String)

///|
/// Immutable schedule IR derived from a semantic tile program. Backends may
/// refine this schedule but cannot change its pure map/fold meaning.
#derive(Debug, Eq)
pub struct AttentionTileSchedule {
  priv program_digest : @luna_attention_tile_ir.AttentionTileProgramDigest
  priv loops : ReadOnlyArray[AttentionLoopCombinator]
  priv compute : @luna_attention_strategy.AttentionTileCompute
  priv memory : @luna_attention_strategy.AttentionTileMemory
  priv subgroups_per_block : Int32
  priv pipeline_stages : Int32
  priv vector_bytes : Int32
  priv shared_memory_bytes : Int64
  priv key_value_partitions : Int32
  priv key_value_partition_grain : Int32
  priv hoist_paged_key_value_page_lookup : Bool
  priv reuse_online_softmax_tile_storage : Bool
  priv matrix_storage_layout : AttentionTileStorageLayout?
  priv canonical : Bytes
  priv digest : AttentionTileScheduleDigest
}

///|
#derive(Debug, Eq)
pub(all) enum AttentionTileScheduleRule {
  InvalidProblem
  InvalidTile
  InvalidVector
  InvalidLoopNest
}

///|
#derive(Debug, Eq)
pub(all) suberror AttentionTileScheduleError {
  InvalidAttentionTileSchedule(AttentionTileScheduleRule)
}
