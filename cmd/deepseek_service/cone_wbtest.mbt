///|
test "cone keeps every live decoder ancestor before the seal and the head" {
  for width in [512, 2048, 4096] {
    let pf : PrefillPlan = {
      cone: true,
      width,
      heads: 2,
      fp8: false,
      pack: false,
      fused_reduce: false,
      wide_experts: false,
      resident_attention: false,
      dense_tiles: false,
      replay: false,
    }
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
            assert_true(n <= width)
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
test "the final replay strip must still populate every encoder key and head" {
  for layer in 0..<40 {
    for cut in [REPLAY_BODY, 20, 24, 28, 32, 36, 40] {
      assert_false(replay_decoder(layer, cut))
    }
    assert_eq(replay_decoder(layer, REPLAY_END), layer >= 20)
  }
  // The failing prompt has 1,184 prefill rows and a separate head.
  let pf : PrefillPlan = {
    cone: true,
    width: 2048,
    heads: 4,
    fp8: true,
    pack: true,
    fused_reduce: false,
    wide_experts: false,
    resident_attention: false,
    dense_tiles: false,
    replay: true,
  }
  assert_eq(pf.replay_strip(1185, false), (1184, REPLAY_END))
  assert_eq(pf.replay_strip(1185, true), (512, REPLAY_BODY))
  assert_eq(pf.replay_strip(673, true), (418, REPLAY_BODY))
  assert_eq(pf.replay_strip(255, true), (254, REPLAY_END))
  for row in 0..<254 {
    let window_rows = if replay_decoder(14, REPLAY_END) {
      row + 1
    } else {
      (931 + row).min(128)
    }
    assert_true(window_rows + ((931 + row) / 2).min(512) <= 640)
  }
}

///|
test "replay wire codes cannot truncate the encoder or bypass its decoder tail" {
  for layer in 0..<40 {
    for cut in [REPLAY_BODY, REPLAY_END, 40] {
      assert_false(cone_stop(layer, cut))
    }
    for cut in [20, 24, 28, 32, 36] {
      assert_eq(cone_stop(layer, cut), layer == cut)
    }
  }
}

///|
test "packed GEMM holds only rank-local planes, never the head or split reduction" {
  let mut bytes = 0L
  for l in 0..<40 {
    for (_, k, n, planes) in packed_shapes(l) {
      assert_eq(k % 128, 0)
      assert_eq(n % 128, 0)
      assert_true(k * planes <= 16384)
      bytes += (k * n * planes).to_int64()
    }
  }
  assert_eq(bytes, 1918894080L)
}

///|
test "each possible suffix keeps the live window on the first omitted layer" {
  let pf : PrefillPlan = {
    cone: true,
    width: 2048,
    heads: 4,
    fp8: false,
    pack: false,
    fused_reduce: false,
    wide_experts: false,
    resident_attention: false,
    dense_tiles: false,
    replay: false,
  }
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

///|
test "direct score stripes and Engram transfers fit their physical buffers" {
  assert_true(CHUNK * DIRECT_KEYS <= CAPACITY * 32)
  for (key, bytes) in [("eng1", 6144), ("eng14", 6144), ("eng_out", 25600)] {
    let step = eng_span(key)
    assert_true(step * bytes <= 8 * 1024 * 1024)
    for rows in [127, 256, 512, 637, 1024, 2048, 4096] {
      let mut total = 0
      for start = 0; start < rows; start = start + step {
        total += step.min(rows - start)
      }
      assert_eq(total, rows)
    }
  }
}

///|
test "bounded replay covers every input once, reserves a disjoint tail and one head" {
  for width in [512, 2048, 4096] {
    let pf : PrefillPlan = {
      cone: true,
      width,
      heads: 4,
      fp8: true,
      pack: true,
      fused_reduce: false,
      wide_experts: false,
      resident_attention: false,
      dense_tiles: false,
      replay: true,
    }
    for end in 513..<=8650 {
      let mut pos = 0
      let mut tails = 0
      while pos < end {
        let (n, cut) = pf.replay_strip(end - pos, pos % 3 == 1)
        if cut == 40 {
          assert_eq(n, 1)
          assert_eq(pos, end - 1)
        } else {
          assert_true(pf.valid_cut(pos, n, cut))
          assert_true(n >= KEEP * 2)
          if cut == REPLAY_END {
            tails += 1
            assert_eq(pos + n, end - 1)
            assert_true(n <= width)
          }
        }
        pos += n
      }
      assert_eq(tails, 1)
    }
    assert_false(pf.valid_cut(0, 253, REPLAY_END))
    assert_false(pf.valid_cut(0, 511, REPLAY_BODY))
  }
}
