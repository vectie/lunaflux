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
      decode_expert(),
      packed_prefill(),
      split(),
      grouped_moe(),
      dspark(),
      "constexpr int capacity=\{POSITION_CAPACITY};",
      "OP position_capacity_\{POSITION_CAPACITY}(){}",
      decode_fused(),
      decode_kv(),
      decode_draft(),
      sparse(),
      prefill_tc(),
      dense_prefill(),
      prefill_pair(),
      attention_tc32(),
      vision(),
      paired_decode(),
    ] {
    b.write_bytesview(@utf8.encode(part + "\n"))
  }
  b.to_bytes()
}
