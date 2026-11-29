///|
/// A partitioned softmax state is `(maximum, denominator, numerator[])`.
/// Statistics are invariant across output components: one owner computes
/// them, publishes them once, then disjoint component owners apply the same
/// ascending-partition numerator fold. Sharing does not reassociate sums.
#derive(Debug, Eq)
pub struct PartitionMerge {
  priv partitions : Int32
  priv dimensions : Int32
}

///|
pub extend PartitionMerge with Eq::{equal, not_equal}

///|
pub extend PartitionMerge with @debug.Debug::{to_repr}

///|
pub fn PartitionMerge::new(
  partitions~ : Int32,
  dimensions~ : Int32,
) -> PartitionMerge? {
  if partitions > 1 && dimensions > 0 {
    Some({ partitions, dimensions, })
  } else {
    None
  }
}

///|
pub fn PartitionMerge::dimensions(self : PartitionMerge) -> (Int32, Int32) {
  (self.partitions, self.dimensions)
}

///|
#derive(Debug, Eq)
pub(all) enum PartitionMergeStep {
  ReducePartitionMaximum
  FormPartitionScalesAndDenominator
  PublishPartitionStatistics
  AccumulatePartitionNumerators
  NormalizePartitionNumerators
}

///|
pub extend PartitionMergeStep with Eq::{equal, not_equal}

///|
pub extend PartitionMergeStep with @debug.Debug::{to_repr}

///|
pub fn PartitionMerge::steps(
  _self : PartitionMerge,
) -> ReadOnlyArray[PartitionMergeStep] {
  [
    ReducePartitionMaximum,
    FormPartitionScalesAndDenominator,
    PublishPartitionStatistics,
    AccumulatePartitionNumerators,
    NormalizePartitionNumerators,
  ]
}

///|
pub fn PartitionMerge::numeric_law(_self : PartitionMerge) -> String {
  "ascending-partition-f32-statistics-v1"
}
