///|
/// A contiguous logical-axis partition. No device topology or instruction
/// geometry participates in this immutable plan.
pub struct TensorAxisPartition {
  priv start : Int32
  priv width : Int32
}

///|
pub fn TensorAxisPartition::new(
  full_width : Int32,
  rank~ : Int32,
  world_size~ : Int32,
) -> Self raise PrecisionPlanError {
  guard full_width > 0 &&
    world_size > 1 &&
    rank >= 0 &&
    rank < world_size &&
    full_width % world_size == 0 else {
    raise IllegalPlacement
  }
  let width = full_width / world_size
  { start: rank * width, width, }
}

///|
pub fn TensorAxisPartition::range(self : Self) -> (Int32, Int32) {
  (self.start, self.width)
}

///|
/// Publication and inter-rank addition are ordered numerical operations.
/// Round-before-reduce is a different program, not an algebraic equivalence:
/// each rank rounds locally, then the collective publishes a BF16 sum.
/// Transport remains an explicit effect outside the local projection.
#derive(Eq, Debug)
pub(all) enum ProjectionPublication {
  LocalBFloat16
  ReduceFloat32BeforeRound
  ReduceBFloat16AfterRound
}

///|
pub extend ProjectionPublication with Eq::{equal, not_equal}

///|
pub extend ProjectionPublication with @debug.Debug::{to_repr}
