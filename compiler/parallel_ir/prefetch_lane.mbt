///|
/// Read-only L2 weight prefetch window overlapped with a cross-rank collective
/// (e.g. during GPU-doorbell RoCE RDMA RTT). Never mutates state or aliases
/// active collective buffers.
#derive(Debug, Eq)
pub struct PrefetchWindow {
  priv collective_site : Int32
  priv target_layer : Int32
  priv bytes : Int64
}

///|
pub extend PrefetchWindow with Eq::{equal, not_equal}

///|
pub extend PrefetchWindow with @debug.Debug::{to_repr}

///|
pub fn PrefetchWindow::new(
  collective_site~ : Int32,
  target_layer~ : Int32,
  bytes~ : Int64,
  l2_budget_bytes~ : Int64 = 25165824L,
) -> PrefetchWindow raise ParallelError {
  guard collective_site >= 0 &&
    target_layer >= 0 &&
    bytes > 0L &&
    bytes % 16L == 0L &&
    bytes <= l2_budget_bytes else {
    raise Capacity
  }
  { collective_site, target_layer, bytes, }
}

///|
pub fn PrefetchWindow::collective_site(self : Self) -> Int32 {
  self.collective_site
}

///|
pub fn PrefetchWindow::target_layer(self : Self) -> Int32 {
  self.target_layer
}

///|
pub fn PrefetchWindow::bytes(self : Self) -> Int64 {
  self.bytes
}
