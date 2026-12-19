///|
/// Controls whether sparse attention runs index-Q / pool selection or treats
/// the entire causal prefix as dense (skipping index-Q work on short contexts).
#derive(Debug, Eq)
pub(all) enum HistoryRegime {
  DenseShort(Int32)
  SparseIndexed(Int32)
}

///|
pub extend HistoryRegime with Eq::{equal, not_equal}

///|
pub extend HistoryRegime with @debug.Debug::{to_repr}

///|
/// First-class lowering schedule for retained-score sparse attention.
/// Replaces `#ifdef LF_STAGE_SPARSE` / `#ifdef LF_REUSE_NUMERATOR` / `#ifdef LF_DENSE_RETAIN`.
#derive(Debug, Eq)
pub(all) enum RetainedScoreLowering {
  SinglePassOrdered
  StagedShortWindow(Int32)
  ChunkedPartitionMerge(Int32, PartitionMerge)
}

///|
pub extend RetainedScoreLowering with Eq::{equal, not_equal}

///|
pub extend RetainedScoreLowering with @debug.Debug::{to_repr}

///|
/// Typed lowering contract for a sparse-attention kernel. Every optimization
/// choice is represented explicitly in MoonBit IR rather than C preprocessor flags.
#derive(Debug, Eq)
pub struct SparseAttentionLowering {
  priv regime : HistoryRegime
  priv score_lowering : RetainedScoreLowering
  priv reuse_numerator : Bool
  priv dense_retain : Bool
}

///|
pub extend SparseAttentionLowering with Eq::{equal, not_equal}

///|
pub extend SparseAttentionLowering with @debug.Debug::{to_repr}

///|
pub fn SparseAttentionLowering::new(
  regime~ : HistoryRegime,
  score_lowering~ : RetainedScoreLowering,
  reuse_numerator~ : Bool = true,
  dense_retain~ : Bool = true,
) -> SparseAttentionLowering? {
  match regime {
    DenseShort(limit) => if limit <= 0 { return None }
    SparseIndexed(pools) => if pools <= 0 { return None }
  }
  match score_lowering {
    SinglePassOrdered => ()
    StagedShortWindow(limit) => if limit <= 0 { return None }
    ChunkedPartitionMerge(chunk_size, _) =>
      if chunk_size <= 0 || chunk_size > 256 {
        return None
      }
  }
  Some({ regime, score_lowering, reuse_numerator, dense_retain, })
}

///|
/// Default high-throughput decode lowering: staged short window with
/// numerator reuse and parallel dense-prefix retain, zero preprocessor flags.
pub fn SparseAttentionLowering::staged_default() -> SparseAttentionLowering {
  {
    regime: SparseIndexed(512),
    score_lowering: StagedShortWindow(512),
    reuse_numerator: true,
    dense_retain: true,
  }
}

///|
/// Split-chunk warp-parallel score + ascending-partition merge lowering.
pub fn SparseAttentionLowering::chunked_merge(
  chunk_size~ : Int32,
  partitions~ : Int32,
  value_dimension~ : Int32,
  dense_short_limit~ : Int32 = 2048,
) -> SparseAttentionLowering? {
  guard PartitionMerge::new(partitions~, dimensions=value_dimension)
    is Some(merge) else {
    return None
  }
  SparseAttentionLowering::new(
    regime=DenseShort(dense_short_limit),
    score_lowering=ChunkedPartitionMerge(chunk_size, merge),
    reuse_numerator=true,
    dense_retain=true,
  )
}

///|
pub fn SparseAttentionLowering::regime(self : Self) -> HistoryRegime {
  self.regime
}

///|
pub fn SparseAttentionLowering::score_lowering(
  self : Self,
) -> RetainedScoreLowering {
  self.score_lowering
}

///|
pub fn SparseAttentionLowering::reuse_numerator(self : Self) -> Bool {
  self.reuse_numerator
}

///|
pub fn SparseAttentionLowering::dense_retain(self : Self) -> Bool {
  self.dense_retain
}

///|
/// Additional scratch bytes per workgroup required by chunked partition merge:
/// each partition publishes `(max_f32, denom_f32, num_f32[value_dimension])`.
pub fn SparseAttentionLowering::extra_workgroup_scratch_bytes(
  self : Self,
) -> Int64 {
  match self.score_lowering {
    ChunkedPartitionMerge(_, merge) => {
      let (partitions, dims) = merge.dimensions()
      partitions.to_int64() * (dims.to_int64() + 2L) * 4L
    }
    SinglePassOrdered | StagedShortWindow(_) => 0L
  }
}
