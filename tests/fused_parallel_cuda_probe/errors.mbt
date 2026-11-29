///|
#derive(Debug, Eq)
pub(all) suberror FusedCudaProbeError {
  FusedCudaProbeRejected(String)
}

///|
fn require_fused_probe(condition : Bool, reason : String) -> Unit raise {
  if !condition {
    raise FusedCudaProbeRejected(reason)
  }
}
