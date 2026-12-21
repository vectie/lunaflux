///|
test "shared compressed prefixes never touch side rings, even at the last valid row" {
  for width in 1..<=MAX_LANES {
    let size = shared_tokens(width)
    assert_true(size >= OUTPUT_LIMIT)
    assert_eq(size % CHUNK, 0)
    assert_true(
      size * width * 1024 + SIDE_BYTES * (width - 1) <= CAPACITY * 1024,
    )
    for lane in 0..<width {
      for op in [CHUNK, 0x10000 | 6, 0x20000] {
        let word = lane_word(op, lane)
        assert_eq(word & 0x3ffff, op)
        assert_eq(read_lane(word, width), lane)
      }
    }
    assert_true(
      (Some(read_lane(lane_word(1, width), width)) catch { _ => None }) is None,
    )
  }
  assert_eq(shared_tokens(1), CAPACITY)
  assert_eq(shared_tokens(8), 25088)
}
