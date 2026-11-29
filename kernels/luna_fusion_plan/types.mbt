///|
/// Backend-neutral semantic fusion families. Device backends may lower these
/// plans, but model builders and schedulers never name a vendor implementation.
#derive(Debug, Eq)
pub(all) enum FusionSemanticFamily {
  QkvQkNormPositionedRopePagedKvWrite
}

///|
#derive(Debug, Eq)
pub(all) enum FusionPlanRule {
  OperationOrder
  Dataflow
  Shape
  PersistentState
  InvalidSelection
  NoFeasibleCut
}

///|
#derive(Debug, Eq)
pub(all) suberror FusionPlanError {
  InvalidFusionPlan(FusionPlanRule)
}

///|
/// Exact Qwen-style attention ingress fusion. This is semantic IR only: it
/// contains no CUDA names, warp width, block size, or device instruction.
pub struct QkvQkNormPositionedRopePagedKvWritePlan {
  priv qkv_operation : @plan.OperationId
  priv qk_norm_operation : @plan.OperationId
  priv rope_operation : @plan.OperationId
  priv attention_operation : @plan.OperationId
  priv kv_layer : @plan.KvLayerId
  priv input_width : Int32
  priv output_width : Int32
  priv query_heads : Int32
  priv kv_heads : Int32
  priv head_dimension : Int32
  priv norm_epsilon : Double
  priv rope_theta : Double
  priv projected_qkv : @plan.ActivationRef
  priv positioned_qkv : @plan.ActivationRef
  priv projected_exclusive : Bool
  priv normalized_exclusive : Bool
}
