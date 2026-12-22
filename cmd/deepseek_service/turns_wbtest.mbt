///|
test "only a verified shorter suffix interrupts and preserves the old ticket" {
  let q = PrefillTurns::new(5)
  q.join(0, 40 * CHUNK, 0)
  assert_true(q.take(0))
  let original = q.ticket[0]
  q.join(1, 2 * CHUNK, 0)
  q.join(2, DIRECT_KEYS + 1, INPUT_LIMIT - DIRECT_KEYS - 1)
  q.join(3, 2 * CHUNK, CHUNK)
  assert_false(q.interrupt(0))
  q.join(4, 3 * CHUNK, 7 * CHUNK)
  assert_false(q.take(4))
  q.step(0, CHUNK, 39 * CHUNK, 1200UL)
  assert_true(q.interrupt(0))
  assert_true(q.take(4))
  q.step(4, CHUNK, 2 * CHUNK, 500UL)
  q.leave(4)
  assert_true(q.take(0))
  assert_eq(q.ticket[0], original)
  q.leave(0)
  assert_true(q.take(1))
}

///|
test "prefer the shortest suffix, stable ties, and respect an almost done owner" {
  let q = PrefillTurns::new(4)
  q.join(2, 6 * CHUNK, 0)
  q.join(3, 3 * CHUNK, DIRECT_KEYS)
  q.join(1, 2 * CHUNK, DIRECT_KEYS)
  q.join(0, 2 * CHUNK, DIRECT_KEYS)
  assert_eq(q.choose(), 1)
  q.leave(1)
  assert_eq(q.choose(), 0)
  q.leave(0)
  assert_eq(q.choose(), 3)
  q.remaining[2] = 3 * CHUNK
  assert_eq(q.choose(), 2)
}

///|
test "a sustained stream of hits must return a chunk to the oldest lane" {
  let q = PrefillTurns::new(3)
  q.join(0, INPUT_LIMIT, 0)
  q.join(1, DIRECT_KEYS, 2 * DIRECT_KEYS)
  q.join(2, 2 * CHUNK, DIRECT_KEYS)
  assert_true(q.take(2))
  q.step(2, CHUNK, CHUNK, PREFILL_TURN_MS)
  assert_true(q.interrupt(2))
  assert_true(q.take(0))
  q.step(0, CHUNK, INPUT_LIMIT - CHUNK, 1UL)
  assert_true(q.interrupt(0))
  assert_true(q.take(2))
  q.step(2, CHUNK, 0, 1UL)
  q.leave(2)
  assert_true(q.take(1))
  for i in 1..<=(DIRECT_KEYS / CHUNK) {
    q.step(1, CHUNK, DIRECT_KEYS - i * CHUNK, 1UL)
  }
  q.leave(1)
  q.join(1, 2 * CHUNK, DIRECT_KEYS)
  assert_true(q.take(0))
}

///|
async test "disconnected head and interrupted owner cannot strand another lane" {
  let q = PrefillTurns::new(3)
  q.join(0, DIRECT_KEYS, 0)
  assert_true(q.take(0))
  q.join(1, CHUNK + 1, DIRECT_KEYS)
  let timed = @async.with_timeout_opt(5, () => {
    defer q.leave(1)
    q.wait(1)
  })
  assert_true(timed is None)
  assert_false(q.interrupt(0))
  q.join(2, 2 * CHUNK, DIRECT_KEYS)
  @async.with_task_group(group => {
    group.spawn_bg(() => {
      q.wait(2)
      defer q.leave(2)
      assert_eq(q.owner, 2)
    })
    @async.sleep(0)
    assert_true(q.interrupt(0))
    q.leave(0)
  })
  assert_eq(q.owner, -1)
  assert_eq(q.choose(), -1)
}
