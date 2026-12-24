///|
/// Text path with shared compressed keys and device-side routing.
/// The 20/20 layer boundary follows the checkpoint's KV ownership boundary.
pub fn source() -> Bytes {
  let b = @buffer.Buffer()
  for
    part in [
      branches(),
      tp(),
      attention(),
      experts(),
      projection(),
      mma(),
      packed_prefill(),
      split(),
      grouped_moe(),
      dspark(),
      decode_fused(),
      decode_kv(),
      decode_draft(),
      sparse(),
      prefill_tc(),
      dense_prefill(),
      prefill_pair(),
      attention_tc32(),
      vision(),
    ] {
    b.write_bytesview(@utf8.encode(part + "\n"))
  }
  b.to_bytes()
}
