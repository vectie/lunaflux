///|
/// Bounded startup input rejected by the canonical device-KV planner.
#derive(Debug, Eq)
pub(all) enum DeviceKvLimitRule {
  TokensPerPage
  TotalPageCount
  ArenaBytes
}

///|
/// Semantic model geometry unsupported by this physical layout version.
#derive(Debug, Eq)
pub(all) enum DeviceKvGeometryRule {
  DType
  Layout
}

///|
/// Checked arithmetic stage that exceeded the signed device-byte envelope.
#derive(Debug, Eq)
pub(all) enum DeviceKvSizeStage {
  PageElements
  PageLogicalBytes
  PageStride
  ComponentStride
  LayerStride
  ArenaBytes
  RegionOffset
}

///|
/// Dimension used by one rejected scalar region lookup.
#derive(Debug, Eq)
pub(all) enum DeviceKvIndexKind {
  Layer
  Page
  Token
  KvHead
  HeadDimension
}

///|
/// Payload-safe failures from pure persistent-KV layout planning.
///
/// Errors contain only fixed semantic categories. They never contain model
/// data, device addresses, native diagnostics, or allocation handles.
#derive(Debug, Eq)
pub(all) suberror DeviceKvLayoutError {
  InvalidLimit(DeviceKvLimitRule)
  UnsupportedGeometry(DeviceKvGeometryRule)
  SizeOverflow(DeviceKvSizeStage)
  ArenaLimitExceeded
  IndexOutOfBounds(DeviceKvIndexKind)
}
