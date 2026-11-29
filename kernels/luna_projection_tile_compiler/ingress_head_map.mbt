///|
/// Pack independent head folds into a workgroup without changing any fold's
/// reduction tree. A subgroup owns one complete head, including its terminal
/// write; tail subgroups have no head and therefore no effects. This is a
/// logical ownership map, not device launch admission: physical workgroup
/// limits belong to the selected backend's capability checks.
#derive(Debug, Eq)
pub struct AttentionIngressHeadMap {
  priv heads : Int32
  priv lanes_per_head : Int32
  priv heads_per_workgroup : Int32
}

///|
pub fn AttentionIngressNumerics::group_heads(
  self : AttentionIngressNumerics,
  heads~ : Int32,
  workgroup_lanes~ : Int32,
) -> AttentionIngressHeadMap raise ProjectionTileCompilerError {
  guard heads > 0 &&
    workgroup_lanes >= self.reduction_lanes &&
    workgroup_lanes % self.reduction_lanes == 0 else {
    raise InvalidProjectionTileCompilation(InvalidProblem)
  }
  {
    heads,
    lanes_per_head: self.reduction_lanes,
    heads_per_workgroup: workgroup_lanes / self.reduction_lanes,
  }
}

///|
pub fn AttentionIngressHeadMap::geometry(
  self : AttentionIngressHeadMap,
) -> (Int32, Int32, Int32) {
  (
    (self.heads - 1) / self.heads_per_workgroup + 1,
    self.heads_per_workgroup,
    self.lanes_per_head,
  )
}

///|
pub fn AttentionIngressHeadMap::head_at(
  self : AttentionIngressHeadMap,
  workgroup : Int32,
  subgroup : Int32,
) -> Int32? {
  let (groups, _, _) = self.geometry()
  guard workgroup >= 0 &&
    workgroup < groups &&
    subgroup >= 0 &&
    subgroup < self.heads_per_workgroup else {
    return None
  }
  // The final partial workgroup must not overflow even for a maximal domain.
  let base = workgroup * self.heads_per_workgroup
  if subgroup < self.heads - base {
    Some(base + subgroup)
  } else {
    None
  }
}

///|
pub extend AttentionIngressHeadMap with @debug.Debug::{to_repr}

///|
pub extend AttentionIngressHeadMap with Eq::{not_equal, equal}
