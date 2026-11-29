///|
#derive(Debug, Eq)
pub(all) enum ProjectionMapBoundary {
  InputWritten
  InputRead
  ResultWritten
  ResultRead
}

///|
/// The strip materialization is shared only for selected-row input. Result
/// redistribution always borrows consumer-group-local storage. Publication
/// and reader release remain separate even when a backend spells them alike.
#derive(Debug, Eq)
pub struct ProjectionMapEffectPlan {
  priv shared_input : Bool
}

///|
pub fn ProjectionResultDemand::map_effect_plan(
  self : ProjectionResultDemand,
) -> ProjectionMapEffectPlan {
  { shared_input: self == QueryRowEnds, }
}

///|
pub fn ProjectionMapEffectPlan::at(
  self : ProjectionMapEffectPlan,
  boundary : ProjectionMapBoundary,
) -> ProjectionStorageFence? {
  match boundary {
    InputWritten =>
      if self.shared_input {
        Some(
          WorkgroupStorage.materialization_effects(reused=true).publication(),
        )
      } else {
        None
      }
    InputRead =>
      if self.shared_input {
        WorkgroupStorage.materialization_effects(reused=true).release()
      } else {
        None
      }
    ResultWritten =>
      Some(
        ConsumerGroupStorage.materialization_effects(reused=true).publication(),
      )
    ResultRead =>
      ConsumerGroupStorage.materialization_effects(reused=true).release()
  }
}

///|
pub extend ProjectionMapBoundary with @debug.Debug::{to_repr}

///|
pub extend ProjectionMapBoundary with Eq::{not_equal, equal}

///|
pub extend ProjectionMapEffectPlan with @debug.Debug::{to_repr}

///|
pub extend ProjectionMapEffectPlan with Eq::{not_equal, equal}
