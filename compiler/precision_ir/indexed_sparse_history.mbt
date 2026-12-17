///|
/// A single append can complete the previous pool as well as fill this
/// frame. Round the live extent to whole pools so no pool spans the wrap.
pub fn IndexedSparseAttentionPrecision::raw_index_rows(self : Self) -> Int32 {
  let h = self.physical_history()
  guard self.paged_history() is Some(domain) && domain.serial_pool_tail() else {
    return h
  }
  let pool = self.index_geometry().2.to_int64()
  let live = self.capacity().0.to_int64() + pool - 1L
  ((live + pool - 1L) / pool * pool).min(h.to_int64()).to_int()
}

///|
/// Immutable storage/effect plan for one request's projected sparse history.
/// Frame rows are appended contiguously; request reset replaces the history.
/// These BF16 bit-copy effects are independent of attention arithmetic and GPU.
pub struct IndexedSparseHistoryPrecision {
  priv attention : IndexedSparseAttentionPrecision
  priv sizes : ReadOnlyArray[Int64]
  priv bytes : Int64
}

///|
pub fn IndexedSparseHistoryPrecision::new(
  attention : IndexedSparseAttentionPrecision,
  maximum_state_bytes~ : Int64,
) -> Self raise PrecisionPlanError {
  let (rows, _) = attention.capacity()
  let history = attention.physical_history()
  let (_, dimension, _, _, _) = attention.index_geometry()
  let (_, heads, keys, values) = attention.attention_geometry()
  let h = history.to_int64()
  let raw = attention.raw_index_rows().to_int64()
  let sizes = [
    expert_checked_mul(expert_checked_mul(raw, dimension.to_int64()), 2L),
    expert_checked_mul(expert_checked_mul(raw, dimension.to_int64()), 2L),
    expert_checked_mul(
      expert_checked_mul(
        expert_checked_mul(h, heads.to_int64()),
        keys.to_int64(),
      ),
      2L,
    ),
    expert_checked_mul(
      expert_checked_mul(
        expert_checked_mul(h, heads.to_int64()),
        values.to_int64(),
      ),
      2L,
    ),
    h * 4L,
    20L,
    if attention.paged_history() is Some(_) {
      12L + rows.to_int64() * 8L
    } else {
      12L
    },
    rows.to_int64() * 4L,
  ]
  // Attention geometry bounds ensure this eight-buffer sum fits Int64.
  let bytes = sizes.fold(init=0L, (sum, size) => sum + size) -
    (if attention.shares_key_value() { sizes[3] } else { 0L })
  guard bytes <= maximum_state_bytes else { raise MemoryBudgetExceeded }
  { attention, sizes: ReadOnlyArray::from_array(sizes), bytes, }
}

///|
pub fn IndexedSparseHistoryPrecision::buffer_owner(
  self : Self,
  index : Int32,
) -> Int32 {
  if index == 3 && self.attention.shares_key_value() {
    2
  } else {
    index
  }
}

///|
pub fn IndexedSparseHistoryPrecision::attention(
  self : Self,
) -> IndexedSparseAttentionPrecision {
  self.attention
}

///|
/// Index keys, pool gates, attention keys/values, valid mask, counts, append
/// descriptor, and absolute query positions, in that order.
pub fn IndexedSparseHistoryPrecision::buffer_bytes(
  self : Self,
) -> ReadOnlyArray[Int64] {
  self.sizes
}

///|
pub fn IndexedSparseHistoryPrecision::state_bytes(self : Self) -> Int64 {
  self.bytes
}
