///|
/// LFV3 control records have zero rows. Both ranks receive exactly the
/// same lane, checkpoint and eviction decisions. Only the leader knows
/// the client capability. Peer history remains necessary for Engram.
const RELEASE = 0

///|
const START = 1

///|
const SEAL = 2

///|
const FORGET = 3

///|
fn GPU::apply_control(
  g : GPU,
  op : Int32,
  id : Int32,
  rows : Int32,
) -> Unit raise {
  let pool = g.tier.unwrap()
  let lane = g.lane
  match op {
    RELEASE => {
      pool.release(lane)
      g.large[lane] = false
    }
    START => {
      pool.begin(lane, id, rows)
      g.large[lane] = true
    }
    SEAL => pool.seal(lane, id, rows)
    FORGET => pool.forget(id)
    _ => fail("invalid paging record")
  }
}

///|
async fn GPU::control(
  g : GPU,
  op : Int32,
  id : Int32,
  rows : Int32,
  ids~ : Array[Int32] = [],
) -> Unit {
  let c = g.channel.unwrap()
  let msg = @buffer.Buffer()
  msg.write_int_le(op)
  msg.write_int_le(lane_word(0, g.lane))
  msg.write_int_le(id)
  msg.write_int_le(rows)
  if op == START {
    for i in 0..<rows {
      msg.write_int_le(ids[i])
    }
  }
  try {
    c.write(msg.to_bytes())
    g.apply_control(op, id, rows)
    guard c.read_exactly(2) == b"OK" else { fail("KV peer mismatch") }
  } catch {
    e => {
      println("TP cache transaction failed: \{e}")
      @env.exit(1)
    }
  }
}

///|
async fn GPU::control_peer(
  g : GPU,
  c : @socket.Tcp,
  op : Int32,
  history : Array[Int32],
) -> Unit {
  guard g.tier is Some(_) else { fail("paging disabled") }
  let data = c.read_exactly(8)
  let id = le(data, 0)
  let rows = le(data, 4)
  guard rows >= 0 && rows <= INPUT_LIMIT && rows % CHUNK == 0 else {
    fail("invalid prefix")
  }
  if op == START {
    history.clear()
    if rows > 0 {
      let b = c.read_exactly(4 * rows)
      for i in 0..<rows {
        history.push(le(b, 4 * i))
      }
    }
  }
  if op == RELEASE {
    history.clear()
  }
  g.apply_control(op, id, rows)
  c.write(b"OK")
}

///|
async fn GPU::evict(g : GPU, reserve : Bool) -> Unit {
  for id in g.book.expire(@env.now(), reserve~) {
    g.control(FORGET, id, 0)
  }
}

///|
async fn GPU::expire_loop(g : GPU) -> Unit {
  while true {
    @async.sleep(30000)
    g.step.acquire()
    defer g.step.release()
    g.evict(false)
  }
}

///|
fn Chat::large(self : Chat, n : Int32, width : Int32) -> Bool {
  n + self.budget() > shared_tokens(width) ||
  self.cache_prompt.unwrap_or(false) ||
  self.prompt_cache_key is Some(_)
}

///|
async fn GPU::begin_request(
  g : GPU,
  lane : Int32,
  chat : Chat,
  ids : Array[Int32],
  spans : Array[(Int32, Bytes)],
) -> (Int32, Int32) {
  if g.tier is None ||
    (lane != 0 && !chat.large(ids.length(), g.lanes.length())) {
    return (0, 0)
  }
  g.enter(lane)
  defer g.step.release()
  g.evict(false)
  let (id, rows) = match chat.prompt_cache_key {
    Some(key) => g.book.lookup(key, ids, spans, @env.now())
    None => (0, 0)
  }
  g.control(START, id, rows, ids~)
  (id, rows)
}

///|
async fn GPU::release_request(g : GPU, lane : Int32) -> Unit {
  if g.large[lane] {
    g.enter(lane)
    defer g.step.release()
    g.control(RELEASE, 0, 0)
  }
}

///|
async fn GPU::checkpoint(
  g : GPU,
  ids : Array[Int32],
  rows : Int32,
  spans : Array[(Int32, Bytes)],
  restored : Int32,
  parent : String?,
) -> String? {
  if restored > 0 {
    // The generation step holds the peer mutex until both snapshots agree.
    // Concurrent descendants keep reading the old immutable checkpoint.
    guard parent is Some(key) &&
      g.tier.unwrap().can_extend(g.lane, restored) &&
      g.book.advance(key, ids, rows, spans, @env.now()) is Some((ticket, id)) else {
      return None
    }
    g.control(SEAL, id, rows)
    return Some(ticket)
  }
  g.evict(true)
  let (ticket, id) = g.book.publish(ids, rows, spans, @env.now())
  g.control(SEAL, id, rows)
  Some(ticket)
}
