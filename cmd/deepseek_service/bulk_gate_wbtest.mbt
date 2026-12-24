///|
test "a burst leaves space for a short conversation and protects the waiter" {
  let gate = BulkGate::new(8, true)
  for _ in 0..<7 {
    assert_true(gate.enter(Arrival::new(21000, 20000, None)))
  }
  let held = Arrival::new(20284, 18854, None)
  assert_true(gate.enter(held))
  assert_false(held.ready)
  assert_false(gate.enter(Arrival::new(202163, 9, None)))
  let chat = Arrival::new(14019, 992, None)
  assert_true(gate.enter(chat))
  assert_true(chat.ready)
  assert_eq(gate.active.length(), 8)
  gate.leave(gate.active[2])
  assert_true(held.ready)
  assert_eq(gate.active.length(), 8)
  assert_eq(gate.pending.length(), 0)
  assert_true(interactive_input(512, 0))
  assert_false(interactive_input(14019, 0))
  for other in [BulkGate::new(8, false), BulkGate::new(2, true)] {
    for _ in 0..<other.width {
      let a = Arrival::new(21000, 20000, None)
      assert_true(other.enter(a))
      assert_true(a.ready)
    }
    assert_false(other.enter(Arrival::new(21000, 20000, None)))
  }
}

///|
test "only explicitly scoped conversations serialize and cancelled turns leave no gap" {
  assert_eq(turn_session(Some("a"), None), None)
  assert_eq(turn_session(None, Some("id")), None)
  assert_eq(turn_session(Some("a"), Some("")), None)
  let gate = BulkGate::new(8, true)
  let session = turn_session(Some("a"), Some("id"))
  let first = Arrival::new(202163, 2621, session)
  let second = Arrival::new(70000, 3210, session)
  let third = Arrival::new(50, 1, session)
  let fourth = Arrival::new(100, 10, session)
  for a in [first, second, third, fourth] {
    assert_true(gate.enter(a))
  }
  assert_eq(gate.active.length(), 1)
  assert_eq(gate.pending.length(), 3)
  for s in [Some(("b", "id")), Some(("a", "other")), None, None] {
    let a = Arrival::new(1024, 10, s)
    assert_true(gate.enter(a))
    assert_true(a.ready)
  }
  gate.leave(third)
  gate.leave(first)
  assert_true(second.ready)
  assert_false(fourth.ready)
  gate.leave(second)
  assert_true(fourth.ready)
  gate.leave(fourth)
  assert_eq(gate.pending.length(), 0)
  assert_eq(gate.active.length(), 4)
}

///|
test "a waiting session cannot jump its own bulk turn or grow indefinitely" {
  let gate = BulkGate::new(8, true)
  for _ in 0..<7 {
    assert_true(gate.enter(Arrival::new(21000, 19900, None)))
  }
  let s = Some(("a", "s"))
  let large = Arrival::new(70000, 100, s)
  assert_true(gate.enter(large))
  for _ in 0..<7 {
    assert_true(gate.enter(Arrival::new(100, 1, s)))
  }
  assert_eq(gate.pending.length(), 8)
  assert_false(gate.enter(Arrival::new(100, 1, s)))
  let other = Arrival::new(100, 1, Some(("a", "new")))
  assert_true(gate.enter(other))
  assert_true(other.ready)
  gate.leave(large)
  assert_eq(gate.pending.length(), 7)
  gate.leave(other)
  assert_eq(gate.pending.length(), 6)
  assert_eq(gate.active.length(), 8)
}

///|
async test "an overflow client gets its turn or leaves without consuming a lane" {
  let server = @http.Server(@socket.Addr::parse("127.0.0.1:0"))
  defer server.close()
  for disconnect in [false, true] {
    let gate = BulkGate::new(8, true)
    let s = Some(("a", "s"))
    let first = Arrival::new(10000, 1, s)
    let second = Arrival::new(21000, 3, s)
    assert_true(gate.enter(first))
    assert_true(gate.enter(second))

    @async.with_timeout(2000, () => {
      defer gate.leave(second)
      let client = @socket.Tcp::connect(server.addr)
      defer client.close()
      let (c, _) = server.accept()
      defer c.close()
      client.write(
        "POST / HTTP/1.1\r\nHost: test\r\nContent-Length: 2\r\n\r\n{}",
      )
      ignore(c.read_request())
      ignore(c.read_all())
      @async.with_task_group(group => {
        group.spawn_bg(() => {
          @async.sleep(5)
          assert_eq(gate.pending.length(), 1)
          if disconnect {
            client.close()
          } else {
            gate.leave(first)
          }
        })
        let cancelled = try {
          gate.wait(second, c, !disconnect)
          false
        } catch {
          _ => true
        }
        assert_eq(cancelled, disconnect)
        assert_eq(second.ready, !disconnect)
        if !disconnect {
          c.write("data: [DONE]\n\n")
          c.end_response()
        }
      })
    })
    assert_eq(gate.pending.length(), 0)
  }
}
