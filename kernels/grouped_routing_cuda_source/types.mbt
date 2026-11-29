///|
#derive(Debug, Eq)
pub(all) enum GroupedRoutingCudaOperation {
  GroupedChoiceAndSelectedWeightF32
}

///|
#derive(Debug, Eq)
pub(all) enum GroupedRoutingNumericalContract {
  SerialF32TopGroupChoiceGatherNormalizeScaleV1
  SerialF32TopGroupChoiceButterflyGatherNormalizeScaleV1
}

///|
#derive(Debug, Eq)
pub(all) suberror GroupedRoutingCudaSourceError {
  InvalidExpertGeometry
  InvalidGroupGeometry
  InvalidMaximumRows
  InvalidScaling
  InvalidFunctionSymbol
  DimensionOverflow
}

///|
/// Family-neutral serial correctness source for grouped expert routing. It
/// grants no compiler, artifact, launch, or execution authority.
pub struct GroupedRoutingCudaSource {
  priv operation : GroupedRoutingCudaOperation
  priv numerical_contract : GroupedRoutingNumericalContract
  priv routed_expert_count : Int32
  priv group_count : Int32
  priv group_score_topk : Int32
  priv selected_group_count : Int32
  priv experts_per_token : Int32
  priv normalize : Bool
  priv scaling : Double
  priv maximum_rows : Int32
  priv function_symbol : String
  priv source : Bytes
}
