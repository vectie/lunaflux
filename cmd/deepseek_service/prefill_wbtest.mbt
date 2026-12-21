///|
test "rotate large prompts at attention or time boundary, yield on completion" {
  assert_false(turn_finished(512, 1100UL, 1))
  assert_false(turn_finished(8704, 23000UL, 179))
  assert_true(turn_finished(8883, 24000UL, 0))
  assert_true(turn_finished(16384, 20000UL, 4096))
  assert_true(turn_finished(2048, 30000UL, 4096))
  assert_eq(DIRECT_KEYS, 16384)
}

///|
async test "decode credit drains early and cannot starve the next turn" {
  let share = DecodeShare::new()
  share.active = 1
  share.credit_ms = 1000
  @async.with_task_group(group => {
    group.spawn_bg(() => share.finish())
    share.yield_decode()
    assert_eq(share.active, 0)
  })
  share.active = 1
  share.credit_ms = 2
  share.yield_decode()
  assert_eq(share.credit_ms, 0)
  assert_eq(share.active, 1)
  share.finish()
  share.yield_decode()
}
