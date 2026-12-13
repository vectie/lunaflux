///|
test "dual vector group bounds leave at most eight row accumulators per vector" {
  for
    (rows, group) in [
      (64, 64),
      (192, 64),
      (512, 512),
      (768, 256),
      (1024, 512),
      (3072, 512),
      (4096, 512),
    ] {
    assert_eq(dual_vector_group_rows(rows), group)
    assert_eq(rows % group, 0)
    assert_true(group / 64 <= 8)
  }
  for bad in [0, 63, 4097] {
    try dual_vector_group_rows(bad) catch {
      InvalidChunk => ()
      _ => fail("wrong shape error")
    } noraise {
      _ => fail("invalid shape admitted")
    }
  }
  // Must reject before examining bytes or allocating a payload.
  try pack_dual_vector_group(Bytes::make(0, b'\x00')[:], 1024, 1024) catch {
    InvalidChunk => ()
    _ => fail("wrong layout error")
  } noraise {
    _ => fail("single-vector layout admitted")
  }
  assert_true(DUAL_VECTOR_WEIGHT_LAYOUT.contains("dual-vector-row512"))
}
