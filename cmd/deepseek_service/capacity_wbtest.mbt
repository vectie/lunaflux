///|
test "relay permits all eight lanes but never creates an engine waiter" {
  let gate = BulkGate::new(8, true)
  let t = Arrival::new(50000, 40000, Some(("a", "s")), output=100)
  assert_true(gate.enter(t, immediate=true))
  assert_false(gate.enter(Arrival::new(10, 5, t.session), immediate=true))
  t.history = Some([1, 2, 3])
  let q = PrefillTurns::new(8)
  assert_true(
    gate.capacity(q, 0, CAPACITY, 1)
    is {
      "capacity_version": Number(1.0, ..),
      "remaining_prefill_tokens": Number(49997.0, ..),
      "kv_reserved_tokens": Number(50100.0, ..),
      "kv_used_tokens": Number(3.0, ..),
      "prefill_tokens_per_second": Null,
      ..
    },
  )
  for _ in 1..<8 {
    assert_true(gate.enter(Arrival::new(50000, 50000, None), immediate=true))
  }
  assert_false(gate.enter(Arrival::new(64, 1, None), immediate=true))
  assert_eq(gate.pending.length(), 0)
  gate.leave(t)
  assert_true(gate.enter(Arrival::new(64, 1, t.session), immediate=true))
}

///|
test "capacity estimates leave the coldest checkpoint first in eviction order" {
  let b = @lease.Book::new(4, 1000UL, weight=rows => rows)
  let ids = [1, 2, 3]
  let (_, cold) = b.publish(ids, 2, [], 1UL, scope=Some("a"))
  ignore(b.publish([4, 5, 6], 2, [], 2UL, scope=Some("a")))
  assert_eq(b.longest("a", ids, [], 3UL, touch=false).unwrap().2, 2)
  assert_eq(b.reserve(2).unwrap(), [cold])
}
