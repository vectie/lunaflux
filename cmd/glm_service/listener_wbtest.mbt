///|
async test "a coordinator starting first waits for the peer listener" {
  let reserved = bind_rank_listener(@socket.Addr::parse("127.0.0.1:0"))
  let address = reserved.addr
  reserved.close()
  @async.with_timeout(3000, () => {
    @async.with_task_group() <| group => {
      group.spawn_bg() <| () => {
        @async.sleep(50)
        let server = bind_rank_listener(address)
        defer server.close()
        let (socket, _) = server.accept()
        socket.close()
      }
      let client = connect_rank_listener(address)
      client.close()
    }
  })
}

///|
async test "absent rendezvous peer releases the partially connected channel" {
  let server = bind_rank_listener(@socket.Addr::parse("127.0.0.1:0"))
  defer server.close()
  let reserved = bind_rank_listener(@socket.Addr::parse("127.0.0.1:0"))
  let address = reserved.addr
  reserved.close()
  let result = @async.with_timeout_opt(200, () => {
    pair_rank_channels(None, server.addr.to_string(), address.to_string())
  })
  assert_true(result is None)
  @async.with_timeout(2000, () => {
    let (client, _) = server.accept()
    defer client.close()
    assert_eq(client.read(FixedArray::make(1, b'\x00'), offset=0, max_len=1), 0)
  })
}

///|
async test "rank listener rebinds a retired connection but rejects live ownership" {
  let listener = bind_rank_listener(@socket.Addr::parse("127.0.0.1:0"))
  let address = listener.addr
  try bind_rank_listener(address) catch {
    _ => ()
  } noraise {
    unexpected => {
      unexpected.close()
      listener.close()
      fail("two live TP listeners share an address")
    }
  }
  let client = @socket.Tcp::connect(address)
  let (peer, _) = listener.accept()
  peer.close()
  let buffer = FixedArray::make(1, b'\x00')
  assert_eq(client.read(buffer, offset=0, max_len=1), 0)
  client.close()
  listener.close()
  let rebound = bind_rank_listener(address)
  rebound.close()
}

///|
async test "rank listener pair releases the first listener if the second bind fails" {
  let vacant = bind_rank_listener(@socket.Addr::parse("127.0.0.1:0"))
  let first_address = vacant.addr
  vacant.close()
  let occupied = bind_rank_listener(@socket.Addr::parse("127.0.0.1:0"))
  defer occupied.close()
  try bind_rank_listeners("\{first_address}", "\{occupied.addr}") catch {
    _ => ()
  } noraise {
    (a, b) => {
      a.close()
      b.close()
      fail("occupied rendezvous bind passed")
    }
  }
  let recovered = bind_rank_listener(first_address)
  recovered.close()
}
