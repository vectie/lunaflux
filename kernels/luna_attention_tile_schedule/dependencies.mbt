///|
/// Readiness is a dependency property, not a vendor copy instruction. In the
/// split form, QK may execute after K arrives while V remains in flight. The
/// ordered softmax/value fold starts only after V arrives. Storage in a ring
/// slot cannot be reused until that fold's last read.
#derive(Debug, Eq)
pub(all) enum AttentionTransferReadiness {
  JoinedKeyValueReadiness
  KeyScoreBeforeValueReadiness
}

///|
/// Pure schedule refinement. The query is an invariant of the outer row/head
/// map. An independent score value permits separate K and V lifetimes: the
/// query-owned fold reuses K after QK and V after PV, without doubling storage.
/// The grouped-query decode family instead retains its two-slot ring.
pub fn AttentionTileSchedule::transfer_readiness(
  self : AttentionTileSchedule,
) -> AttentionTransferReadiness {
  if self.fragment_ownership() == QueryOwnedFragments &&
    self.memory == AttentionAsyncStagedShared &&
    self.pipeline_stages == 1 {
    KeyScoreBeforeValueReadiness
  } else if (
      self.compute == AttentionGroupedQuerySplitSubgroupDot ||
      self.compute == AttentionGroupedQueryBlockwiseDot ||
      self.compute == AttentionGroupedQueryDualScoreBlockwiseDot ||
      self.compute == AttentionGroupedQueryFmaBlockwiseDot ||
      self.compute == AttentionGroupedQueryMatrixQkPv ||
      self.compute is AttentionGroupedQueryOwnedBlockwiseDot(..)
    ) &&
    self.memory == AttentionAsyncStagedShared &&
    self.pipeline_stages == 2 {
    KeyScoreBeforeValueReadiness
  } else {
    JoinedKeyValueReadiness
  }
}
