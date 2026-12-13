///|
test "S512 request geometry changes metadata traffic without changing weights or layout" {
  let raw = Bytes::from_array(
    Array::makei(512 * 1024 * 2, i => if i % 2 == 0 { b'\x80' } else { b'\x3c' })[:],
  )
  for offset in [0UL, 2048UL, 127UL * 2048UL] {
    let group = AdaptiveWeightGroup::new(offset, 512, 1024, raw[:])
    let short = AdaptiveWeightPlan::new([group], dual_vector=true)
    let long = AdaptiveWeightPlan::new(
      [group],
      dual_vector=true,
      stream512=true,
    )
    assert_false(short.uses_stream512())
    assert_true(long.uses_stream512())
    assert_eq(long.layout_identity(), short.layout_identity())
    assert_eq(
      long.to_json(),
      short.to_json(),
      msg="resident weight identity is geometry independent",
    )
    assert_eq(long.metadata().to_array(), short.metadata().to_array())
    assert_eq(long.physical_bytes(), short.physical_bytes())
    assert_eq(
      long.pack(offset, 512, 1024, raw[:]),
      short.pack(offset, 512, 1024, raw[:]),
    )
    assert_eq(
      long.metadata_read_bytes(),
      if offset == 0UL {
        512UL
      } else {
        1024UL
      },
    )
    assert_true(long.metadata_read_bytes() < short.metadata_read_bytes())
  }
  let tail = AdaptiveWeightGroup::new(0UL, 128, 1024, raw[:128 * 1024 * 2])
  let old = AdaptiveWeightPlan::new([tail], dual_vector=true)
  let next = AdaptiveWeightPlan::new([tail], dual_vector=true, stream512=true)
  assert_eq(next.metadata_read_bytes(), old.metadata_read_bytes())
  try AdaptiveWeightPlan::new([tail], stream512=true) catch {
    InvalidChunk => ()
    _ => fail("wrong error")
  } noraise {
    _ => fail("S512 admitted without dual-vector bank geometry")
  }
}
