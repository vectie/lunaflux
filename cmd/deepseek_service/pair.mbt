///|
/// Step descriptors and packed image rows share the private connection.
/// Every attention all-reduce and expert stripe exchange runs inside CUDA.
async fn open_peer(
  g : GPU,
  pair : @nccl.DirectPair,
  port : String,
) -> @socket.Tcp {
  let addr = @socket.Addr::parse("127.0.0.1:" + port)
  let c = if g.tp == 1 {
    let listener = @socket.TcpServer(addr, reuse_addr=true)
    defer listener.close()
    let (conn, _) = listener.accept()
    conn
  } else {
    let mut conn = None
    while conn is None {
      let link = @socket.Tcp::connect(addr) catch {
        _ => {
          @async.sleep(500)
          continue
        }
      }
      // The tunnel can accept TCP before the remote listener is ready.
      let marker = link.read_exactly(4) catch {
        _ => {
          link.close()
          @async.sleep(500)
          continue
        }
      }
      guard marker == b"LFV9" else {
        link.close()
        fail("TP protocol")
      }
      conn = Some(link)
    }
    conn.unwrap()
  }
  errdefer c.close()
  if g.tp == 1 {
    c.write(b"LFV9")
  }
  let width = @buffer.Buffer()
  width.write_int_le(g.lanes.length())
  width.write_int_le(if g.tier is Some(_) { 1 } else { 0 })
  width.write_int_le(if g.batch.enabled { 1 } else { 0 })
  width.write_int_le(g.pf.width)
  width.write_int_le(g.pf.heads)
  width.write_int_le(if g.pf.fp8 { 1 } else { 0 })
  width.write_int_le(g.pf.pack_code())
  width.write_int_le(if g.pf.replay { 1 } else { 0 })
  width.write_int_le(2) // RoCE verification + RoCE fast-path next-draft
  c.write(width.to_bytes())
  guard le(c.read_exactly(4), 0) == g.lanes.length() else {
    fail("TP lane mismatch")
  }
  guard le(c.read_exactly(4), 0) == (if g.tier is Some(_) { 1 } else { 0 }) else {
    fail("TP cache mode mismatch")
  }
  guard le(c.read_exactly(4), 0) == (if g.batch.enabled { 1 } else { 0 }) else {
    fail("TP pack mode mismatch")
  }
  guard c.read_exactly(24) == width.to_bytes()[12:].to_owned() else {
    fail("TP prefill plan mismatch")
  }
  c.write(pair.hello)
  let data = pair.connect(c.read_exactly(64))
  let layout = @buffer.Buffer()
  layout.write_bytesview(data)
  layout.write_int64_le(g.tp.to_int64())
  g.put("link", layout.to_bytes())
  c.write(b"OK")
  guard c.read_exactly(2) == b"OK" else { fail("peer init") }
  println("TP2 RoCE ready rank=\{g.tp}")
  c
}

///|
fn valid_tp(pos : Int32, rows : Int32) -> Bool {
  let decode = rows >= 1 && rows <= 6
  let prefill = rows >= 7 && rows <= CHUNK && pos % 2 == 0
  pos >= 0 && (decode || prefill) && pos <= CAPACITY - rows
}

///|
fn rewind(tokens : Array[Int32], pos : Int32) -> Unit raise {
  guard pos >= 0 && pos <= tokens.length() else { fail("invalid TP history") }
  while tokens.length() > pos {
    ignore(tokens.pop())
  }
}

///|
fn stage_local(
  g : GPU,
  t : Tables,
  history : Array[Int32],
  ids : Array[Int32],
  head : Bool,
  visual : Bytes,
  depth~ : Int32 = 40,
  ahead~ : Array[Int32] = [],
  spill~ : Bool = false,
  other~ : Array[Int32]? = None,
) -> Unit raise {
  let prof = g.dec.profile
  let t0 = if prof { @env.now() } else { 0UL }
  let pos = history.length()
  if ids.length() <= 6 && visual.length() == 0 && t.files.length() == 2 {
    for i, id in ids {
      guard id >= 0 && id < VISUAL_ROW else { fail("invalid TP token") }
      history.push(id)
      t.prefetch_slot(history, i)
    }
    let t_pf = if prof { @env.now() } else { 0UL }
    for i in 0..<ids.length() {
      t.read_slot_into_eng(i)
    }
    let t_rd = if prof { @env.now() } else { 0UL }
    let nbytes = ids.length() * 12288
    g.put("eng1", Bytes::from_array(t.eng_bufs[0][:nbytes]))
    g.put("eng14", Bytes::from_array(t.eng_bufs[1][:nbytes]))
    let t1 = if prof { @env.now() } else { 0UL }
    if spill && g.large[g.lane] {
      g.tier.unwrap().stage(g.lane, pos)
    }
    let graph = g.submit(g.tp, ids, pos, head, depth~)
    t.lookahead(history, ahead)
    if g.large[g.lane] {
      g.tier.unwrap().pipeline(g.lane, pos)
    }
    finish(graph)
    if prof {
      let t2 = @env.now()
      println(
        "prof rank=\{g.tp} rows=\{ids.length()} pos=\{pos} pf_ms=\{t_pf-t0} rd_ms=\{t_rd-t_pf} h2d_ms=\{t1-t_rd} gpu_ms=\{t2-t1}",
      )
    }
    return
  }
  let lookups = []
  let dense = if visual.length() > 0 {
    FixedArray::make(ids.length() * ROW_BYTES, b'\x00')
  } else {
    FixedArray::make(0, b'\x00')
  }
  let mut consumed = 0
  for i, id in ids {
    guard id >= 0 && id <= VISUAL_ROW else { fail("invalid TP token") }
    let current = if i >= CHUNK && other is Some(back) { back } else { history }
    current.push(id)
    if id == VISUAL_ROW {
      guard consumed + ROW_BYTES <= visual.length() else {
        fail("missing visual row")
      }
      dense.blit_from_bytes(i * ROW_BYTES, visual, consumed, ROW_BYTES)
      consumed += ROW_BYTES
    } else {
      lookups.push((i, t.prefetch(current)))
    }
  }
  guard consumed == visual.length() else { fail("visual row mismatch") }
  if consumed > 0 {
    g.put("visual", Bytes::from_array(dense[:]))
  }
  let t_pf = if prof { @env.now() } else { 0UL }
  if ids.length() <= 6 && consumed == 0 && t.files.length() == 2 {
    for item in lookups {
      t.read_into_eng(item.1, item.0)
    }
    let t_rd = if prof { @env.now() } else { 0UL }
    let nbytes = ids.length() * 12288
    g.put("eng1", Bytes::from_array(t.eng_bufs[0][:nbytes]))
    g.put("eng14", Bytes::from_array(t.eng_bufs[1][:nbytes]))
    let t1 = if prof { @env.now() } else { 0UL }
    if spill && g.large[g.lane] {
      g.tier.unwrap().stage(g.lane, pos)
    }
    let graph = g.submit(g.tp, ids, pos, head, depth~)
    t.lookahead(history, ahead)
    if g.large[g.lane] {
      g.tier.unwrap().pipeline(g.lane, pos)
    }
    finish(graph)
    if prof {
      let t2 = @env.now()
      println(
        "prof rank=\{g.tp} rows=\{ids.length()} pos=\{pos} pf_ms=\{t_pf-t0} rd_ms=\{t_rd-t_pf} h2d_ms=\{t1-t_rd} gpu_ms=\{t2-t1}",
      )
    }
    return
  }
  let rows = []
  for item in lookups {
    rows.push((item.0, t.read_rows(item.1)))
  }
  for j, l in [1, 14] {
    let buf = FixedArray::make(ids.length() * 12288, b'\x00')
    for row in rows {
      let base = row.0 * 12288 + g.tp * 6144
      buf.blit_from_bytes(base, row.1, j * 6144, 6144)
    }
    g.put("eng\{l}", Bytes::from_array(buf[:]))
  }
  let t1 = if prof { @env.now() } else { 0UL }
  if spill && g.large[g.lane] {
    g.tier.unwrap().stage(g.lane, pos)
  }
  let graph = g.submit(g.tp, ids, pos, head, depth~)
  t.lookahead(history, ahead)
  if g.large[g.lane] {
    g.tier.unwrap().pipeline(g.lane, pos)
  }
  finish(graph)
  // Compact followers already own these device planes. Only paged
  // followers need to export the extra block to a private volume.
  if other is Some(_) && g.large[g.batch.second] {
    let i = g.batch.second
    g.tier
    .unwrap()
    .append_compact(
      i,
      g.batch.compact[i],
      g.batch.offset,
      g.batch.offset + CHUNK,
    )
  }
  if prof {
    let t2 = @env.now()
    println(
      "prof rank=\{g.tp} rows=\{ids.length()} pos=\{pos} eng_ms=\{t1-t0} gpu_ms=\{t2-t1}",
    )
  }
}

///|
async fn tp_worker(g : GPU, t : Tables, c : @socket.Tcp) -> Unit {
  let histories : Array[Array[Int32]] = Array::makei(g.lanes.length(), _ => [])
  while true {
    let msg = c.read_exactly(8)
    let pos = le(msg, 0)
    let raw_n = le(msg, 4)
    g.lane = read_lane(raw_n, g.lanes.length())
    let history = histories[g.lane]
    if (raw_n & 0x20000) != 0 {
      let mut d_pos = pos
      let mut d_seed = le(c.read_exactly(4), 0)
      while true {
        let hist = histories[g.lane]
        let q = g.dspark_submit(d_seed, d_pos)
        if d_pos <= hist.length() {
          rewind(hist, d_pos)
          hist.push(d_seed)
          t.warm_seed(hist)
          ignore(hist.pop())
        }
        finish(q)
        // Consume the paired verification before accepting the next RoCE command.
        let ids = verify_followup(
          g.verify_descriptor(b""),
          g.lane,
          d_pos,
          d_seed,
        )
        rewind(hist, d_pos)
        stage_local(g, t, hist, ids, true, b"")
        // Fast-path: wait on RoCE for either another neural draft (~10 us)
        // or a zero sentinel to yield back to TCP for prefill/control/copy.
        let next = g.verify_descriptor(b"")
        let next_word = le(next, 4)
        if next_word == 0 {
          break
        }
        guard (next_word & 0x20000) != 0 else {
          fail("unexpected RoCE fast-path command")
        }
        g.lane = read_lane(next_word, g.lanes.length())
        d_pos = le(next, 0)
        d_seed = le(next, 8)
      }
      continue
    }
    let head = (raw_n & 0x10000) != 0
    let depth = if (raw_n & CONE_FLAG) != 0 {
      let limit = le(c.read_exactly(4), 0)
      guard (limit >= 20 && limit < 40 && limit % 4 == 0) ||
        (g.pf.replay && (limit == REPLAY_BODY || limit == REPLAY_END)) else {
        fail("TP cone depth")
      }
      limit
    } else {
      40
    }
    let n = raw_n & 0x1fff
    if n == 0 {
      g.control_peer(c, pos, history)
      continue
    }
    if n == PACKED_ROWS && depth == 40 {
      let ext = c.read_exactly(8)
      let second = le(ext, 0)
      let offset = le(ext, 4)
      guard g.batch.enabled &&
        !head &&
        second > 0 &&
        second < histories.length() &&
        second != g.lane &&
        valid_pair_cursor(history.length(), pos, g.large[g.lane]) &&
        valid_pair_cursor(histories[second].length(), offset, g.large[second]) &&
        pos % CHUNK == 0 &&
        offset % CHUNK == 0 else {
        fail("invalid TP pair")
      }
      let data = c.read_exactly(n * 4)
      let ids = Array::makei(n, i => le(data, 4 * i))
      // Compact requests do not send START/RELEASE control records.
      // Reset both Engram histories on slot reuse, as for one stream.
      rewind(history, pos)
      rewind(histories[second], offset)
      g.batch.second = second
      g.batch.offset = offset
      defer g.batch.clear()
      stage_local(g, t, history, ids, false, b"", other=Some(histories[second]))
      continue
    }
    guard valid_tp(pos, n) ||
      (depth < 40 && !head && g.pf.valid_cut(pos, n, depth)) else {
      fail("invalid TP batch")
    }
    rewind(history, pos)
    let data = c.read_exactly(n * 4)
    let ids = Array::makei(n, fn(i) { le(data, i * 4) })
    let mut count = 0
    for id in ids {
      if id == VISUAL_ROW {
        count += 1
      }
    }
    let visual = if count == 0 {
      b""
    } else {
      c.read_exactly(count * ROW_BYTES)
    }
    let ahead = if (raw_n & AHEAD_FLAG) != 0 {
      let k = le(c.read_exactly(4), 0)
      guard k > 0 && k <= g.pf.width else { fail("TP prefetch length") }
      let buf = c.read_exactly(k * 4)
      Array::makei(k, j => le(buf, j * 4))
    } else {
      []
    }
    stage_local(
      g,
      t,
      history,
      ids,
      head,
      visual,
      depth~,
      ahead~,
      spill=(raw_n & SPILL_FLAG) != 0,
    )
  }
}

///|
async fn verify_rows(
  g : GPU,
  t : Tables,
  c : @socket.Tcp,
  history : Array[Int32],
  ids : Array[Int32],
  head : Bool,
  visual~ : Bytes = b"",
  depth~ : Int32 = 40,
  ahead~ : Array[Int32] = [],
  spill~ : Bool = false,
  after_draft~ : Bool = false,
) -> Array[Int32] {
  let n = ids.length()
  guard valid_tp(history.length(), n) ||
    (depth < 40 && !head && g.pf.valid_cut(history.length(), n, depth)) else {
    fail("invalid TP batch")
  }
  let msg = @buffer.Buffer()
  msg.write_int_le(history.length())
  let flags = (if spill { SPILL_FLAG } else { 0 }) |
    (if head { 0x10000 } else { 0 }) |
    (if depth < 40 { CONE_FLAG } else { 0 }) |
    (if ahead.is_empty() { 0 } else { AHEAD_FLAG })
  msg.write_int_le(lane_word(n | flags, g.lane))
  if depth < 40 {
    msg.write_int_le(depth)
  }
  for id in ids {
    msg.write_int_le(id)
  }
  // The two ranks share the sequence number of a captured graph. A
  // failed step cannot be retried on the same pair. Keep HTTP disconnects
  // outside this scope so cancelling a stream does not restart the service.
  try {
    if after_draft {
      guard n <= 6 && flags == 0x10000 && visual.length() == 0 else {
        fail("invalid draft followup")
      }
      ignore(g.verify_descriptor(msg.to_bytes()))
    } else {
      g.exit_roce_wait()
      c.write(msg.to_bytes())
    }
    if visual.length() != 0 {
      c.write(visual)
    }
    if !ahead.is_empty() {
      let extra = @buffer.Buffer()
      extra.write_int_le(ahead.length())
      for id in ahead {
        extra.write_int_le(id)
      }
      c.write(extra.to_bytes())
    }
    stage_local(g, t, history, ids, head, visual, depth~, ahead~, spill~)
    if after_draft {
      g.roce_wait = true
      g.roce_since = @env.now()
    }
  } catch {
    e => {
      println("TP rank step failed: \{e}")
      @env.exit(1)
    }
  }
  if !head {
    return []
  }
  let bytes = g.get("chosen")
  let result = Array::makei(if n > 6 { 1 } else { n }, fn(i) {
    le(bytes, i * 4)
  })
  for v in result {
    guard v >= 0 && v < 129280 else { fail("invalid TP prediction") }
  }
  result
}

///|
fn draft_depth(bytes : Bytes) -> Int32 {
  let seed_ms = 40.0F
  let row_ms = 4.2F
  let mut best = 1.0F / seed_ms
  let mut width = 0
  let mut probability = 1.0F
  let mut expected = 1.0F
  let mut cost = seed_ms
  for j in 0..<5 {
    // Verifying the preceding row already scores the end marker.
    if le(bytes, 4 * (j + 1)) == 1 {
      break
    }
    let p = Float::reinterpret_from_uint(
      le(bytes, 4 * (6 + j)).reinterpret_as_uint(),
    )
    guard p > 0.0F && p <= 1.0F else { break }
    probability *= p
    expected += probability
    cost += row_ms
    let rate = expected / cost
    if rate > best {
      width = j + 1
      best = rate
    }
  }
  width
}

///|
async fn dspark_draft(
  g : GPU,
  t : Tables,
  c : @socket.Tcp,
  history : Array[Int32],
  seed : Int32,
  pos : Int32,
  max_width~ : Int32 = 5,
) -> Array[Int32] {
  let msg = @buffer.Buffer()
  msg.write_int_le(pos)
  msg.write_int_le(lane_word(0x20000, g.lane))
  msg.write_int_le(seed)
  let prof = g.dec.profile
  let t0 = if prof { @env.now() } else { 0UL }
  try {
    if g.roce_wait {
      g.roce_wait = false
      ignore(g.verify_descriptor(msg.to_bytes()))
    } else {
      c.write(msg.to_bytes())
    }
    let q = g.dspark_submit(seed, pos)
    t.warm_seed(history)
    finish(q)
  } catch {
    e => {
      println("TP dspark step failed: \{e}")
      @env.exit(1)
    }
  }
  let bytes = g.get("mtp_ids")
  let chosen_width = if !g.dec.calibrated {
    draft_depth(bytes)
  } else {
    g.dec.choose_draft_depth(bytes, max_width~)
  }
  let out = Array::makei(chosen_width, fn(i) { le(bytes, (i + 1) * 4) })
  if prof {
    println("prof dspark pos=\{pos} depth=\{out.length()} ms=\{@env.now()-t0}")
  }
  for v in out {
    guard v >= 0 && v < 129280 else { fail("invalid dspark prediction") }
  }
  out
}

///|
/// Exercise a full prompt stripe and two back-to-back FP32 reductions
/// before either rank spends minutes loading the checkpoint.
fn probe_wire(g : GPU) -> Unit raise {
  let rows = g.scratch_rows()
  let meta = @buffer.Buffer()
  for v in [0, 0, 0, rows] {
    meta.write_int_le(v)
  }
  g.token = "token0"
  g.rows = rows
  g.put("token0", meta.to_bytes())
  let data = @buffer.Buffer()
  for _ in 0..<(rows * 5120) {
    data.write_int_le(if g.tp == 0 { 0x3f800000 } else { 0x40000000 })
  }
  g.put("oa_sum", data.to_bytes())
  let stripe = FixedArray::make(rows * 7 * 2304 * 2, (g.tp + 1).to_byte())
  g.put("act", Bytes::from_array(stripe[:]))
  g.exchange("tp_act", "act")
  g.exchange("tp_sum", "oa_sum")
  let q = g.ctx.create_ordered_kernel_executor(
    g.stream,
    g.launches[:],
    policy=OrderedKernelCaptureRequired,
  )
  defer (q.close() catch { _ => () })
  g.launches.clear()
  q.launch_captured()
  q.record_completion()
  finish(q)
  let values = g.get("oa_sum")
  for i in 0..<(rows * 5120) {
    guard le(values, 4 * i) == 0x40400000 else { fail("FP32 sum mismatch") }
  }
  let received = g.get("act")
  for i in 0..<received.length() {
    guard received[i].to_int() == 1 + i / 2304 % 2 else {
      fail("expert stripe mismatch")
    }
  }
  println("RoCE transport verified")
}
