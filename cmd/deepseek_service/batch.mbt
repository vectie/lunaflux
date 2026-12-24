///|
/// Only the holder of the prefill turn may borrow a queued request. The
/// follower retains its own KV, Engram history, HTTP stream and checkpoint.
priv struct WaitingPrompt {
  shared : Int32
  ids : Array[Int32]
  history : Array[Int32]
  mut packed : Int32
  mut shared_ms : UInt64
}

///|
const PACKED_ROWS : Int32 = 2 * CHUNK

///|
fn valid_pair_cursor(length : Int32, pos : Int32, paged : Bool) -> Bool {
  pos == length || (!paged && pos == 0)
}

///|
priv struct Batch {
  enabled : Bool
  waiting : FixedArray[WaitingPrompt?]
  compact : Array[Array[@device.Allocation]]
  back : Map[String, @device.KernelArgument]
  mut second : Int32
  mut offset : Int32
}

///|
fn Batch::new(width : Int32, enabled : Bool) -> Batch {
  {
    enabled,
    waiting: FixedArray::make(width, None),
    compact: [[]],
    back: Map([]),
    second: -1,
    offset: 0,
  }
}

///|
/// Leave the last complete chunk, partial tail, checkpoint and head with
/// the request owner. Never borrow a partially restored prefix.
fn WaitingPrompt::available(self : WaitingPrompt) -> Bool {
  let pos = self.history.length()
  pos == self.packed &&
  (self.shared == 0 || pos + CHUNK < self.shared) &&
  pos + CHUNK <= DIRECT_KEYS &&
  self.ids.length() - pos > 2 * CHUNK
}

///|
/// Keep the first uncontended turn private. A queued short owner may
/// use spare time after measuring the first pair. Longer prompts cannot
/// finish in a direct turn, so cap their extra debt at one block.
fn can_share_turn(
  queued : Bool,
  received : Int32,
  given : Int32,
  done : Int32,
  left : Int32,
  elapsed : UInt64,
) -> Bool {
  if !queued || elapsed >= PREFILL_TURN_MS {
    return false
  }
  if done + left > DIRECT_KEYS {
    return given <= received
  }
  let processed = done + given
  let projected = processed + left + CHUNK
  processed == 0 ||
  elapsed * projected.to_uint64() < PREFILL_TURN_MS * processed.to_uint64()
}

///|
fn Batch::find(
  self : Batch,
  lane : Int32,
  compact~ : Bool = false,
) -> (Int32, WaitingPrompt)? {
  for i in 1..<self.waiting.length() {
    if i != lane && self.waiting[i] is Some(p) && p.available() {
      return Some((i, p))
    }
  }
  // Slot zero owns the wide mapping. With a compact turn owner it can
  // occupy the front of the graph without swapping queue ownership.
  if compact && lane > 0 && self.waiting[0] is Some(p) && p.available() {
    return Some((0, p))
  }
  None
}

///|
/// Stateless projections use all 1,024 rows. Only stateful kernels must
/// address two independent 512-row views. Index scoring is already striped.
fn separate_state(symbol : String) -> Bool {
  match symbol {
    "save_kv"
    | "pool2"
    | "index_key"
    | "attend_prefill_pair"
    | "attend_prefill_quad"
    | "attend_tc32"
    | "mtp_save_kv" => true
    _ => false
  }
}

///|
fn GPU::back_arg(g : GPU, key : String) -> @device.KernelArgument? {
  if g.batch.back.get(key) is Some(p) {
    Some(p)
  } else if g.batch.second >= 0 && g.lanes[g.batch.second].get(key) is Some(p) {
    Some(p)
  } else {
    g.regions.get(key)
  }
}

///|
fn GPU::batch_views(g : GPU) -> Unit raise {
  for
    (key, stride) in [
      ("token0", 16),
      ("token1", 16),
      ("token2", 16),
      ("kv", 1024),
      ("pooled", 1024),
      ("scores", 1024),
      ("ik", 256),
      ("q", 65536),
      ("sel", 2048),
      ("attention", 65536),
      ("oa_sum", 20480),
    ] {
    let n = (CHUNK * stride).to_int64()
    g.batch.back[key] = region(g.buffers[key], n, n)
  }
  // The RoCE scratch holds at most 102 rows. Reuse the original 512-row
  // stripe plan twice, including the two-row final stripe in each half.
  let t = @buffer.Buffer()
  for n in [0, 0, 0, CHUNK] {
    t.write_int_le(n)
  }
  g.buffer("half_rows", 16)
  g.put("half_rows", t.to_bytes())
}

///|
fn Batch::clear(self : Batch) -> Unit {
  self.second = -1
  self.offset = 0
}

///|
async fn packed_step(
  g : GPU,
  t : Tables,
  c : @socket.Tcp,
  owner : WaitingPrompt,
  follower : Int32,
  p : WaitingPrompt,
) -> Int32 {
  let turn = g.lane
  let (front, back, second) = if follower == 0 {
    guard turn > 0 && !g.large[turn] else { fail("two wide mappings") }
    g.lane = 0
    (p, owner, turn)
  } else {
    (owner, p, follower)
  }
  let offset = back.history.length()
  let all = Array::makei(PACKED_ROWS, i => {
    if i < CHUNK {
      front.ids[front.history.length() + i]
    } else {
      back.ids[offset + i - CHUNK]
    }
  })
  let msg = @buffer.Buffer()
  msg.write_int_le(front.history.length())
  msg.write_int_le(lane_word(PACKED_ROWS, g.lane))
  msg.write_int_le(second)
  msg.write_int_le(offset)
  for id in all {
    msg.write_int_le(id)
  }
  try {
    let begin = @env.now()
    g.exit_roce_wait()
    c.write(msg.to_bytes())
    g.batch.second = second
    g.batch.offset = offset
    defer g.batch.clear()
    stage_local(g, t, front.history, all, false, b"", other=Some(back.history))
    p.shared_ms += @env.now() - begin
    p.packed += CHUNK
    g.prefill.remaining[follower] = p.ids.length() - p.history.length()
  } catch {
    e => {
      println("TP paired step failed: \{e}")
      @env.exit(1)
    }
  }
  g.lane = turn
  -1
}
