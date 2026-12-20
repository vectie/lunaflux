///|
/// Immutable compiler lowering plan for `DeepSeek-V4.1-Flash-1214` TP2 AOT
/// CUDA codegen. All sharding, grouping, and pruning decisions are expressed
/// as pure functional IR values rather than preprocessor `#ifdef` flags.
pub struct DecodeLoweringPlan {
  tp_head_sharded : Bool
  tp_engram_sharded : Bool
  expert_grouped_verify : Bool
  dspark_mtp_layers : Int32
  expert_top_p : Double
}

///|
pub fn DecodeLoweringPlan::flash1214_tp2(
  expert_top_p~ : Double = 1.0,
) -> DecodeLoweringPlan {
  {
    tp_head_sharded: true,
    tp_engram_sharded: true,
    expert_grouped_verify: true,
    dspark_mtp_layers: 3,
    expert_top_p,
  }
}
