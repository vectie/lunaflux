///|
#derive(Debug, Eq)
suberror KvWriteProbeRejected {
  KvWriteProbeRejected(String)
}

///|
fn require_kv_probe(
  condition : Bool,
  reason : String,
) -> Unit raise KvWriteProbeRejected {
  if !condition {
    raise KvWriteProbeRejected(reason)
  }
}
