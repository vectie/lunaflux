///|
test "cone keeps every live decoder ancestor before the seal and the head" {
  for width in [512, 2048, 4096] {
    let pf : PrefillPlan = { cone: true, width, heads: 2, fp8: false, }
    for end in [1, 511, 512, 513, 2667, 3180, 4608, 8193, 16434, 74869, 524288] {
      for seal in [0, (end - 1) / CHUNK * CHUNK] {
        let mut pos = 0
        let mut last_skip = 0
        let mut saw_seal = seal == 0
        while pos < end {
          let (n, depth) = pf.strip(pos, end, seal, false)
          assert_true(n > 0 && n <= width && pos + n <= end)
          if depth < 40 {
            let boundary = if seal > 0 { seal } else { end - 1 }
            assert_true(depth >= 20 && depth % 4 == 0)
            for skipped in depth..<40 {
              assert_true(pos + n + (41 - skipped) * 127 <= boundary)
            }
            assert_true(n == CHUNK || n == width)
            if depth == 20 {
              last_skip = pos + n
            }
          } else {
            assert_true(n <= CHUNK)
          }
          pos += n
          if pos == seal {
            saw_seal = true
          }
        }
        assert_true(saw_seal)
        if last_skip > 0 {
          assert_true(last_skip + 21 * 127 <= end - 1)
          assert_true(seal == 0 || last_skip + 21 * 127 <= seal)
        }
      }
    }
    assert_eq(pf.strip(0, 74869, 0, true), (512, 20))
    assert_eq(pf.strip(0, 74869, 0, false), (width, 20))
  }
}

///|
test "each possible suffix keeps the live window on the first omitted layer" {
  let pf : PrefillPlan = { cone: true, width: 2048, heads: 4, fp8: false, }
  let full = { ..pf, cone: false, }
  for gap in 0..<=CONE_ROWS {
    let end = CHUNK + gap + 1
    let (rows, depth) = pf.strip(0, end, 0, false)
    assert_eq(rows, CHUNK)
    // Trace the MTP window back through each decoder attention input.
    let mut oldest = end - 1 - 127
    for i in 0..<20 {
      oldest -= 127
      if 39 - i >= depth {
        assert_true(rows <= oldest)
      }
    }
    assert_eq(full.strip(0, end, 0, false), (CHUNK, 40))
  }
  let mut pos = 0
  for expected in [20, 24, 28, 32, 36, 40, 40] {
    let (rows, depth) = pf.strip(pos, 4859, 0, false)
    assert_eq(depth, expected)
    pos += rows
  }
  assert_eq(pos, 4859)
}

///|
test "TP prefill flags cannot alias the draft bit or another resident" {
  for lane in 0..<8 {
    let w = lane_word(CONE_FLAG | SPILL_FLAG | AHEAD_FLAG | 4096, lane)
    assert_eq(w & 0x1fff, 4096)
    assert_eq(read_lane(w, 8), lane)
    assert_eq(w & 0x30000, 0)
  }
}
