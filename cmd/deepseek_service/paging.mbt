///|
/// LFV3 control records have zero rows. Both ranks receive exactly the
/// same lane, checkpoint and eviction decisions. Only the leader knows
/// the prefix directory. Peer history remains necessary for Engram.
const RELEASE = 0

///|
const START = 1

///|
const SEAL = 2

///|
const FORGET = 3

///|
const BRANCH = 4

///|
const VERIFY = 5

///|
// A dedicated relay serves a single deployment. A more specific relay
// namespace always wins, even during a rolling upgrade.
fn prefix_scope(header : String?, dedicated : Bool) -> String? {
  match header {
    Some(s) if !s.is_empty() => Some("relay/" + s)
    None if dedicated => Some("dedicated")
    _ => None
  }
}

///|
fn Chat::user_rows(chat : Chat, ids : Array[Int32]) -> Int32 {
  if chat.messages.last() is Some({ role: "user", .. }) {
    last_user_rows(ids)
  } else {
    0
  }
}

///|
// Count only the final user segment. DSML output prefixes after the
// assistant delimiter and tool responses are not new user input.
fn last_user_rows(ids : Array[Int32]) -> Int32 {
  let mut end = -1
  for i = ids.length() - 1; i >= 0; i = i - 1 {
    if ids[i] == 128804 {
      end = i
    } else if ids[i] == 128803 && end > i {
      return end - i - 1
    }
  }
  0
}

///|
/// A single aligned seal already covers both positions for short turns.
fn shared_boundary(user_start : Int32, final_rows : Int32) -> Int32 {
  let boundary = user_start / CHUNK * CHUNK
  if boundary < final_rows {
    boundary
  } else {
    0
  }
}

///|
/// Never publish a temporary closing instruction. When a tool extends a
/// short user turn, keep the common seal and grow a private suffix.
fn seal_plan(
  enabled : Bool,
  length : Int32,
  user_start : Int32,
  reused : Int32,
  restored : Int32,
) -> (Int32, Int32, Int32) {
  guard enabled else { return (0, 0, 0) }
  let last = (length - 1) / CHUNK * CHUNK
  let shared = shared_boundary(user_start, last)
  let parent_id = if shared > 0 && reused <= shared { 0 } else { restored }
  (last, shared, parent_id)
}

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
    SEAL | BRANCH => pool.seal(lane, id, rows, branch=op == BRANCH)
    FORGET => g.forget(id)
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
  let grant = if (op == SEAL || op == BRANCH) && !g.recovery.is_empty() {
    g.book.unwrap().grant(id)
  } else {
    b""
  }
  if op == SEAL || op == BRANCH {
    guard grant.length() <= GRANT_PAGE - g.recovery.length() else {
      fail("KV grant size")
    }
    msg.write_int_le(grant.length())
    msg.write_bytesview(grant)
  }
  if op == START {
    for i in 0..<rows {
      msg.write_int_le(ids[i])
    }
  }
  try {
    g.exit_roce_wait()
    c.write(msg.to_bytes())
    g.apply_control(op, id, rows)
    if op == SEAL || op == BRANCH {
      g.retain(id, grant)
    }
    guard c.read_exactly(2) == b"OK" else { fail("KV peer mismatch") }
  } catch {
    e => {
      println("TP cache transaction failed: \{e}")
      @env.exit(1)
    }
  }
}

///|
const PING : Int32 = 99

///|
async fn GPU::ping_peer(g : GPU) -> Bool {
  if !g.peer_healthy {
    return false
  }
  if g.tp != 0 {
    return true
  }
  guard g.channel is Some(c) else { return false }
  g.step.acquire()
  defer g.step.release()
  try {
    g.exit_roce_wait()
    let msg = @buffer.Buffer()
    msg.write_int_le(PING)
    msg.write_int_le(lane_word(0, 0))
    c.write(msg.to_bytes())
    let ok = c.read_exactly(2) == b"OK"
    if !ok {
      g.peer_healthy = false
    }
    ok
  } catch {
    _ => {
      g.peer_healthy = false
      false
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
  if op == PING {
    c.write(b"OK")
    return
  }
  guard g.tier is Some(_) else { fail("paging disabled") }
  let data = c.read_exactly(8)
  let id = le(data, 0)
  let rows = le(data, 4)
  guard rows >= 0 && rows <= INPUT_LIMIT && rows % CHUNK == 0 else {
    fail("invalid prefix")
  }
  if op == VERIFY {
    let parent = le(c.read_exactly(4), 0)
    let digest = c.read_exactly(32)
    let ok = g.validate_local(id, parent, rows, digest)
    c.write(if ok { b"OK" } else { b"NO" })
    return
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
  if op == SEAL || op == BRANCH {
    let n = le(c.read_exactly(4), 0)
    guard n >= 0 && n <= GRANT_PAGE - g.recovery.length() else {
      fail("KV grant size")
    }
    if n > 0 {
      g.retain(id, c.read_exactly(n))
    }
  }
  c.write(b"OK")
}

///|
async fn GPU::evict(g : GPU) -> Unit {
  for id in g.book.unwrap().expire(@env.now()) {
    g.control(FORGET, id, 0)
  }
}

///|
async fn GPU::expire_loop(g : GPU) -> Unit {
  while true {
    @async.sleep(30000)
    g.step.acquire()
    defer g.step.release()
    g.evict()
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
  scope : String?,
  user : Int32,
  boundary : Boundary?,
) -> (String?, Int32, Int32) {
  if g.tier is None ||
    (lane != 0 && !chat.large(ids.length(), g.lanes.length())) {
    return (None, 0, 0)
  }
  g.enter(lane)
  defer g.step.release()
  g.evict()
  let book = g.book.unwrap()
  if scope is Some(owner) && chat.cache_prompt == Some(true) {
    // One missing root and one missing child are the maximum depth.
    for _ in 0..<2 {
      guard best_match(
          book,
          owner,
          ids,
          spans,
          boundary,
          @env.now(),
          indexed=true,
        )
        is Some((_, candidate, _)) &&
        book.pending(candidate) else {
        break
      }
      if g.verify_chain(candidate) {
        break
      }
    }
  }
  let (parent, id, rows) = match (scope, chat.prompt_cache_key) {
    (Some(owner), _) if chat.cache_prompt == Some(true) =>
      match
        best_match(book, owner, ids, spans, boundary, @env.now(), touch=true) {
        Some((key, id, rows)) => (Some(key), id, rows)
        None => (None, 0, 0)
      }
    (None, Some(key)) => {
      let (id, rows) = book.lookup(key, ids, spans, @env.now())
      (Some(key), id, rows)
    }
    _ => (None, 0, 0)
  }
  book.count("input", amount=ids.length())
  book.count("reused", amount=rows)
  book.count(
    if rows > 0 {
      "matched"
    } else if ids.length() <= CHUNK {
      "short"
    } else if chat.cache_prompt != Some(true) {
      "disabled"
    } else {
      "miss"
    },
  )
  g.control(START, id, rows, ids~)
  if scope is Some(_) {
    println(
      "prefix lane=\{lane} prompt=\{ids.length()} reused=\{rows} user=\{user} messages=\{chat.messages.length()}",
    )
  }
  (parent, id, rows)
}

///|
async fn GPU::release_request(g : GPU, lane : Int32) -> Unit {
  if g.large[lane] {
    g.enter(lane)
    defer g.step.release()
    g.control(RELEASE, 0, 0)
  } else if g.roce_wait {
    g.enter(lane)
    defer g.step.release()
    g.exit_roce_wait() catch {
      e => {
        g.peer_healthy = false
        println("TP RoCE release failed: \{e}")
        @env.exit(1)
      }
    }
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
  scope : String?,
  base~ : Int32 = 0,
) -> (String, Int32)? {
  let book = g.book.unwrap()
  g.evict()
  if base > 0 && !book.can_branch(base, rows) {
    return None
  }
  if restored > 0 && !g.tier.unwrap().can_extend(g.lane, restored) {
    return None
  }
  guard book.reserve(rows, replacing=restored, parent=base) is Some(evicted) else {
    return None
  }
  for id in evicted {
    g.control(FORGET, id, 0)
  }
  if restored > 0 {
    // The generation step holds the peer mutex until both snapshots agree.
    // Concurrent descendants keep reading the old immutable checkpoint.
    guard parent is Some(key) &&
      book.advance(key, ids, rows, spans, @env.now()) is Some((ticket, id)) else {
      return None
    }
    g.control(SEAL, id, rows)
    return Some((ticket, id))
  }
  let (ticket, id) = book.publish(
    ids,
    rows,
    spans,
    @env.now(),
    scope~,
    parent=base,
  )
  g.control(if base == 0 { SEAL } else { BRANCH }, id, rows)
  Some((ticket, id))
}
