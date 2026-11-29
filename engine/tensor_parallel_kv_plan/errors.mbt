///|
/// Exact startup or lookup rule rejected by rank-local KV admission.
#derive(Debug, Eq)
pub(all) enum TensorParallelKvPlanRule {
  BindingCount
  Rank
  WorldSize
  ModelIdentity
  ModelGeneration
  DeviceTarget
  DeviceOrdinal
  LayoutVersion
  KvHeadDivisibility
  RankArenaCeiling
  SizeOverflow
  FullArenaReplication
  PageIndex
  LayerIndex
  TokenIndex
  LocalKvHeadIndex
  HeadDimensionIndex
}

///|
/// Payload-safe failure from startup admission or scalar address projection.
#derive(Debug, Eq)
pub(all) suberror TensorParallelKvPlanError {
  RejectedTensorParallelKvPlan(rule~ : TensorParallelKvPlanRule, rank~ : Int32)
}

///|
fn rejected(
  rule : TensorParallelKvPlanRule,
  rank : Int32,
) -> TensorParallelKvPlanError {
  RejectedTensorParallelKvPlan(rule~, rank~)
}
