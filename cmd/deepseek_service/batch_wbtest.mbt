///|
test "pack only complete cold chunks and leave the checkpoint to its owner" {
  let b = Batch::new(4, true)
  let small : WaitingPrompt = {
    ids: Array::make(2 * CHUNK, 1),
    history: [],
    packed: 0,
  }
  let p : WaitingPrompt = {
    ids: Array::make(3 * CHUNK + 1, 1),
    history: [],
    packed: 0,
  }
  b.waiting[0] = Some(p)
  b.waiting[1] = Some(small)
  b.waiting[2] = Some(p)
  assert_true(b.find(1) is Some((2, _)))
  assert_true(b.find(2) is None)
  for _ in 0..<CHUNK {
    p.history.push(3)
  }
  assert_false(p.available())
  p.packed = CHUNK
  assert_true(p.available())
  for _ in 0..<CHUNK {
    p.history.push(4)
  }
  p.packed += CHUNK
  assert_false(p.available())
  b.waiting[2] = None
  assert_true(b.find(1) is None)
}

///|
test "batch dispatch keeps state private and shares projections" {
  for
    k in ["save_kv", "pool2", "index_key", "attend_prefill_pair", "mtp_save_kv"] {
    assert_true(separate_state(k))
  }
  for
    k in [
      "mat_tp_32_hb10", "mat_moe_prefill_hb6", "mix", "group_experts_prefill",
    ] {
    assert_false(separate_state(k))
  }
  assert_eq(read_lane(lane_word(PACKED_ROWS, 7), 8), 7)
  assert_eq(lane_word(PACKED_ROWS, 7) & 0xffff, 1024)
  assert_true(shared_tokens(MAX_LANES) >= DIRECT_KEYS)
}

///|
test "pair only queued work that can give time back without losing the turn" {
  assert_false(can_share_turn(false, 0, 0, 0, 8192, 0UL))
  assert_true(can_share_turn(true, 0, 0, 0, 8192, 0UL))
  assert_false(can_share_turn(true, 0, CHUNK, CHUNK, 7680, 2000UL))
  assert_true(can_share_turn(true, CHUNK, CHUNK, CHUNK, 7680, 2000UL))
  assert_false(can_share_turn(true, CHUNK, CHUNK, CHUNK, 7680, 4000UL))
  assert_false(can_share_turn(true, 0, 0, 0, DIRECT_KEYS + 1, 0UL))
}
