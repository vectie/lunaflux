///|
test "exact reduction covers every row once without crossing a receive slot" {
  let slot = 8 * 1024 * 1024
  assert_true((REDUCE_ROWS + 1) * REDUCE_ROW_BYTES > slot)
  for rows in KEEP..<=4096 {
    let mut next = 0
    for (base, n) in reduce_stripes(rows) {
      assert_eq(base, next)
      assert_true(n > 0 && n * REDUCE_ROW_BYTES <= slot)
      next += n
    }
    assert_eq(next, rows)
  }
}

///|
test "packed peer plan distinguishes fused and legacy publications" {
  let pf : PrefillPlan = {
    cone: true,
    width: 2048,
    heads: 4,
    fp8: true,
    pack: true,
    fused_reduce: true,
    wide_experts: false,
    resident_attention: false,
    dense_tiles: false,
    replay: true,
  }
  let legacy = { ..pf, fused_reduce: false, }
  let wide = { ..pf, wide_experts: true, }
  let resident = { ..pf, resident_attention: true, }
  let dense = { ..pf, dense_tiles: true, }
  assert_eq(dense.pack_code(), 5)
  assert_eq(dense.expert_tile(2048, false), 32)
  assert_eq(resident.pack_code(), 4)
  assert_eq(resident.expert_tile(2048, false), 32)
  assert_eq(wide.pack_code(), 3)
  assert_eq(wide.expert_tile(2048, false), 64)
  assert_eq(wide.expert_tile(KEEP, false), 64)
  assert_eq(wide.expert_tile(KEEP - 1, false), 32)
  assert_eq(wide.expert_tile(1024, true), 32)
  assert_eq(pf.expert_tile(2048, false), 32)
  assert_eq(pf.pack_code(), 2)
  assert_eq(legacy.pack_code(), 1)
  assert_eq({ ..legacy, pack: false, }.pack_code(), 0)
  // Count the two long cold prompts in the one-pass fixture. The head
  // uses the normal decode path. Each half of the backbone runs 20 layers.
  let mut old_publications = 0
  let mut new_publications = 0
  let mut extra_rows = 0
  for prompt in [4859, 9500] {
    let mut left = prompt
    while left > 1 {
      let (rows, depth) = pf.replay_strip(left, false)
      let old = (rows + CHUNK - 1) / CHUNK
      if rows > CHUNK {
        extra_rows += old * CHUNK - rows
      }
      old_publications += old
      new_publications += reduce_stripes(rows).length()
      if depth == REPLAY_END {
        old_publications += 1
        new_publications += reduce_stripes(KEEP).length()
      }
      left -= rows
    }
    assert_eq(left, 1)
  }
  // Each layer performs one attention and one expert reduction.
  assert_eq(old_publications * 40, 1240)
  assert_eq(new_publications * 40, 920)
  assert_eq(extra_rows * 40 * REDUCE_ROW_BYTES, 201113600)
}
