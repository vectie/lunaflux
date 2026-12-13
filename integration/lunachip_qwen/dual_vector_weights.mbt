///|
/// Experimental layout identity. This does not enable a device capability.
pub const DUAL_VECTOR_WEIGHT_LAYOUT : String = "adaptive-12-13-14-dual-vector-row512-k256-subtile64/v1"

///|
/// Eight 64-lane row groups leave one feedback phase per input vector.
/// Finish all K columns of a group before reusing its accumulators.
pub fn dual_vector_group_rows(rows : Int32) -> Int32 raise TransferError {
  context16_group_rows(rows).min(512)
}

///|
/// Packs each source word once; both consumers must share these same bytes.
/// The 1024-row single-vector layout is deliberately not admitted here.
/// Offline preparation only until a distinct device capability is published.
pub fn pack_dual_vector_group(
  source : BytesView,
  rows : Int32,
  columns : Int32,
) -> AdaptivePackedGroup raise TransferError {
  if rows > 512 {
    raise InvalidChunk
  }
  pack_adaptive_group(source, rows, columns)
}
