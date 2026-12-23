///|
test "pack only complete cold chunks and leave the checkpoint to its owner" {
  let b = Batch::new(4, true)
  let small : WaitingPrompt = {
    shared: 0,
    ids: Array::make(2 * CHUNK, 1),
    history: [],
    packed: 0,
    shared_ms: 0UL,
  }
  let p : WaitingPrompt = {
    shared: 0,
    ids: Array::make(3 * CHUNK + 1, 1),
    history: [],
    packed: 0,
    shared_ms: 0UL,
  }
  b.waiting[0] = Some(p)
  assert_false(({ ..p, shared: CHUNK, } : WaitingPrompt).available())
  b.waiting[1] = Some(small)
  b.waiting[2] = Some(p)
  assert_true(b.find(1) is Some((2, _)))
  assert_true(b.find(2) is None)
  assert_true(b.find(2, compact=true) is Some((0, _)))
  assert_true(b.find(1, compact=true) is Some((2, _)))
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
  assert_true(b.find(1, compact=true) is None)
}

///|
test "batch dispatch keeps state private and shares projections" {
  for
    k in [
      "save_kv", "pool2", "index_key", "attend_prefill_pair", "attend_tc32", "mtp_save_kv",
    ] {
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
  assert_true(can_share_turn(true, 0, CHUNK, CHUNK, 7680, 2000UL))
  assert_true(can_share_turn(true, CHUNK, CHUNK, CHUNK, 7680, 2000UL))
  assert_false(can_share_turn(true, CHUNK, CHUNK, CHUNK, 7680, 4000UL))
  assert_true(can_share_turn(true, 0, 0, 0, DIRECT_KEYS + 1, 0UL))
  assert_false(can_share_turn(true, 0, CHUNK, CHUNK, DIRECT_KEYS, 2000UL))
  assert_false(can_share_turn(true, 0, 0, 0, 8192, PREFILL_TURN_MS))
}

///|
test "compact peer reuse resets only a new stream, never a partial history" {
  assert_true(valid_pair_cursor(400, 0, false))
  assert_false(valid_pair_cursor(400, 0, true))
  assert_false(valid_pair_cursor(1024, 512, false))
  assert_false(valid_pair_cursor(0, 512, false))
  assert_true(valid_pair_cursor(512, 512, true))
  assert_true(valid_pair_cursor(512, 512, false))
}

///|
test "a waiting hit blocks cold work sharing until it leaves" {
  let q = PrefillTurns::new(3)
  q.join(0, 8 * CHUNK, 0)
  q.join(1, 7 * CHUNK, 0)
  assert_false(q.pending_priority())
  q.join(2, 2 * CHUNK, 4 * CHUNK)
  assert_true(q.pending_priority())
  q.leave(2)
  assert_false(q.pending_priority())
}
