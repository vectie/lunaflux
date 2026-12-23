///|
test "queue status accounts for measured work and live tickets only" {
  let q = PrefillTurns::new(3)
  q.join(0, 8192, 0)
  q.join(1, 3072, 0)
  assert_true(q.take(0))
  assert_true(q.status(2) is { "estimated_wait_ms": Null, .. })
  q.step(0, 512, 7680, 256UL)
  assert_eq(q.status(2), {
    "active_lanes": 2,
    "max_lanes": 3,
    "queued_lanes": 1,
    "remaining_prefill_tokens": 10752,
    "estimated_wait_ms": 5376,
  })
  q.disconnected[1] = true
  assert_true(q.status(2) is { "queued_lanes": Number(0.0, ..), .. })
  q.leave(1)
  q.leave(0)
  assert_true(q.status(0) is { "estimated_wait_ms": Number(0.0, ..), .. })
}

///|
async test "a disconnected waiter cannot acquire the GPU" {
  let q = PrefillTurns::new(2)
  q.join(1, 8192, 0)
  q.disconnected[1] = true
  let cancelled = try {
    q.wait(1)
    false
  } catch {
    _ => true
  }
  assert_true(cancelled)
  assert_eq(q.owner, -1)
}

///|
async test "real socket EOF wakes a blocked non-streaming prefill" {
  let server = @http.Server(@socket.Addr::parse("127.0.0.1:0"))
  defer server.close()
  let q = PrefillTurns::new(2)
  q.join(0, 8192, 0)
  q.join(1, 8192, 0)
  assert_true(q.take(0))
  @async.with_timeout(2000, () => {
    let client = @socket.Tcp::connect(server.addr)
    defer client.close()
    let (c, _) = server.accept()
    defer c.close()
    client.write("POST / HTTP/1.1\r\nHost: test\r\nContent-Length: 2\r\n\r\n{}")
    ignore(c.read_request())
    ignore(c.read_all())
    @async.with_task_group(group => {
      group.spawn_bg(() => q.watch(1, c), no_wait=true)
      @async.sleep(5)
    })
    assert_false(q.disconnected[1])
    @async.with_task_group(group => {
      group.spawn_bg(() => q.watch(1, c), no_wait=true)
      group.spawn_bg(() => {
        @async.sleep(5)
        client.close()
      })
      let cancelled = try {
        ignore(wait_prefill(q, 1, c, false))
        false
      } catch {
        _ => true
      }
      assert_true(cancelled)
      assert_true(q.disconnected[1])
      assert_eq(q.owner, 0)
    })
  })
}
