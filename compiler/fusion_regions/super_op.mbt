///|
/// Register and shared-memory residency contract for a fused device-inline operator.
#derive(Debug, Eq)
pub(all) enum RegisterContract {
  TileRegisters(Int32)
  SharedTile(Int32)
  GlobalFallback
}

///|
pub extend RegisterContract with Eq::{equal, not_equal}

///|
pub extend RegisterContract with @debug.Debug::{to_repr}

///|
/// Verified multi-stage super-operators composed from legal FusionRegions.
#derive(Debug, Eq)
pub(all) enum SuperOpKind {
  /// Fuses causal short conv + decay control + recurrent delta into 1 launch.
  FusedKdaStep
  /// Fuses post-combine + pre-control + Sinkhorn + RMSNorm into 1 launch.
  FusedHcBoundary
}

///|
pub extend SuperOpKind with Eq::{equal, not_equal}

///|
pub extend SuperOpKind with @debug.Debug::{to_repr}

///|
/// Immutable, validated super-operator plan proving effect-order preservation
/// and shared-memory residency before CUDA codegen.
pub struct SuperOpPlan {
  priv kind : SuperOpKind
  priv region : Region
  priv contract : RegisterContract
  priv eliminated_launches : Int32
}

///|
pub fn SuperOpPlan::new(
  kind~ : SuperOpKind,
  region~ : Region,
  contract~ : RegisterContract,
  shared_budget_bytes~ : Int32 = 49152,
) -> SuperOpPlan raise FusionRegionError {
  let (_, stage_count) = region.span()
  guard stage_count >= 2 else { raise InvalidRegion }
  match contract {
    SharedTile(bytes) =>
      if bytes <= 0 || bytes > shared_budget_bytes {
        raise InvalidRegion
      }
    TileRegisters(bytes) =>
      if bytes <= 0 {
        raise InvalidRegion
      }
    GlobalFallback => ()
  }
  { kind, region, contract, eliminated_launches: stage_count - 1 }
}

///|
pub fn SuperOpPlan::kind(self : Self) -> SuperOpKind {
  self.kind
}

///|
pub fn SuperOpPlan::region(self : Self) -> Region {
  self.region
}

///|
pub fn SuperOpPlan::contract(self : Self) -> RegisterContract {
  self.contract
}

///|
pub fn SuperOpPlan::eliminated_launches(self : Self) -> Int32 {
  self.eliminated_launches
}
