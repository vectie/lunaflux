///|
/// Restart may bind after the previous connection closed into TIME_WAIT.
/// This never enables multiple live owners or load-balanced port sharing.
async fn bind_rank_listener(address : @socket.Addr) -> @socket.TcpServer {
  TcpServer(address, reuse_addr=true)
}

///|
async fn bind_rank_listeners(
  control : String,
  rendezvous : String,
) -> (@socket.TcpServer, @socket.TcpServer) {
  let first = bind_rank_listener(@socket.Addr::parse(control))
  errdefer first.close()
  let second = bind_rank_listener(@socket.Addr::parse(rendezvous))
  (first, second)
}

///|
/// A rank opens its two listeners after loading CUDA modules. Retry only
/// connection refusal before any protocol bytes are sent. The caller owns
/// one deadline for both sockets. Never reconnect an established session.
async fn connect_rank_listener(address : @socket.Addr) -> @socket.Tcp {
  for delay = 10; ; {
    try @socket.Tcp::connect(address) catch {
      @os_error.OSError(_) as err if err.is_ECONNREFUSED() => {
        @async.sleep(delay)
        continue Int32::min(delay * 2, 500)
      }
      error => raise error
    } noraise {
      socket => return socket
    }
  }
}

///|
async fn pair_rank_channels(
  listeners : (@socket.TcpServer, @socket.TcpServer)?,
  control : String,
  rendezvous : String,
) -> (@socket.Tcp, @socket.Tcp) {
  match listeners {
    Some((a, b)) => {
      let (c, _) = a.accept()
      errdefer c.close()
      let (r, _) = b.accept()
      (c, r)
    }
    None => {
      let c = connect_rank_listener(@socket.Addr::parse(control))
      errdefer c.close()
      (c, connect_rank_listener(@socket.Addr::parse(rendezvous)))
    }
  }
}
