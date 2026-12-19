///|
/// Short-context text path. All eligible compressed rows fit in index_topk.
/// The 20/20 layer boundary follows the checkpoint's KV ownership boundary.
pub fn source() -> Bytes {
  let b = @buffer.Buffer()
  for part in [branches(), attention(), experts()] {
    b.write_bytesview(@utf8.encode(part + "\n"))
  }
  for
    (k, n, w) in [
      (5120, 2304, 40),
      (5120, 2304, 48),
      (5120, 2304, 80),
      (2304, 5120, 40),
      (2304, 5120, 48),
      (2304, 5120, 80),
      (5120, 1280, 80),
      (5120, 512, 80),
      (1280, 32768, 80),
      (4096, 1024, 80),
      (8192, 5120, 80),
      (5120, 129280, 96),
    ] {
    b.write_bytesview(
      @exl.exl3_mul1_gemv_source(
        symbol="mat_\{k}_\{n}_\{w}",
        rows=1,
        hidden=k,
        output_dim=n,
        trellis_words_u16=w,
        packed_scales=true,
      ),
    )
    b.write_byte(10)
  }
  b.to_bytes()
}
