///|
const ENGRAM_CACHE_SLOTS : Int32 = 65536

///|
priv struct Tables {
  files : Array[@root.ApprovedFile]
  map : Bytes
  profile : @model.Profile
  split : Array[Int32]
  rank : Int32
  cache_keys : Array[FixedArray[Int32]]
  cache_vals : Array[FixedArray[Byte]]
  raw_buf : FixedArray[Byte]
  eng_bufs : Array[FixedArray[Byte]]
  idx_buf : FixedArray[Int32]
}

///|
fn Tables::open(
  root : @root.ApprovedRoot,
  files : Map[String, Entry],
  rank : Int32,
) -> Tables raise {
  fn meta(path : String) -> Bytes raise {
    let f = root.open_file(@root.ApprovedRelativeLocator::new(path))
    defer f.close()
    f.read_immutable_snapshot(maximum_bytes=16777216L)
  }
  let config = meta("cake-store/" + files["config.json"].sha256)
  let p = @model.parse(config)
  let lookup = meta("assets/engram-token-map.bin")
  let tok = meta("cake-store/" + files["tokenizer.json"].sha256)
  let split = p.check_map(
    lookup,
    Bytes::from_array(@crypto.sha256(tok)[:]),
    Bytes::from_array(@crypto.sha256(config)[:]),
  )
  let tables : Array[@root.ApprovedFile] = []
  let cache_keys : Array[FixedArray[Int32]] = []
  let cache_vals : Array[FixedArray[Byte]] = []
  errdefer (for f in tables {
    f.close()
  })
  for j, l in p.engram_layer_ids {
    let f = root.open_file(
      @root.ApprovedRelativeLocator::new("engram/engram-l\{l}-r\{rank}of2.bin"),
    )
    tables.push(f)
    cache_keys.push(FixedArray::make(ENGRAM_CACHE_SLOTS, -1))
    cache_vals.push(FixedArray::make(ENGRAM_CACHE_SLOTS * 512, b'\x00'))
    let total = p.engram_num_embeddings[j]
    @model.check_table(
      read(f, 0L, 48),
      layer=l,
      lo=if rank == 0 { 0 } else { split[j] },
      hi=if rank == 0 { split[j] } else { total },
      total~,
      size=f.stamp().byte_count(),
    )
  }
  {
    files: tables,
    map: lookup,
    profile: p,
    split,
    rank,
    cache_keys,
    cache_vals,
    raw_buf: FixedArray::make(264, b'\x00'),
    eng_bufs: [
      FixedArray::make(6 * 12288, b'\x00'),
      FixedArray::make(6 * 12288, b'\x00'),
    ],
    idx_buf: FixedArray::make(6 * 24, 0),
  }
}

///|
fn Tables::rows(t : Tables, tokens : Array[Int32]) -> Bytes raise {
  t.read_rows(t.prefetch(tokens))
}

///|
/// Queue misses for the entire verification or prompt block before waiting
/// for any page. Cache replacement and exact reads still run in token order.
fn Tables::prefetch(
  t : Tables,
  tokens : Array[Int32],
) -> FixedArray[Int32] raise {
  let indices = FixedArray::make(t.files.length() * 12, 0)
  let mut from = tokens.length()
  while from > 0 && tokens.length() - from < 4 && tokens[from - 1] != VISUAL_ROW {
    from -= 1
  }
  for j, f in t.files {
    let ids = t.profile.engram_rows(t.map, j, tokens[from:])
    let offset = if t.rank == 0 { 0 } else { t.split[j] }
    for h in 0..<12 {
      let row = ids[12 * t.rank + h] - offset
      indices[j * 12 + h] = row
      if t.cache_keys[j][row & (ENGRAM_CACHE_SLOTS - 1)] != row {
        f.prefetch_at(position=4096L + row.to_int64() * 264L, byte_count=264)
      }
    }
  }
  indices
}

///|
/// Zero-allocation prefetch into `t.idx_buf` at `row * 24` for decode (rows <= 6).
fn Tables::prefetch_slot(
  t : Tables,
  tokens : Array[Int32],
  row : Int32,
) -> Unit raise {
  let base = row * 24
  let mut from = tokens.length()
  while from > 0 && tokens.length() - from < 4 && tokens[from - 1] != VISUAL_ROW {
    from -= 1
  }
  for j, f in t.files {
    let ids = t.profile.engram_rows(t.map, j, tokens[from:])
    let offset = if t.rank == 0 { 0 } else { t.split[j] }
    for h in 0..<12 {
      let r = ids[12 * t.rank + h] - offset
      t.idx_buf[base + j * 12 + h] = r
      if t.cache_keys[j][r & (ENGRAM_CACHE_SLOTS - 1)] != r {
        f.prefetch_at(position=4096L + r.to_int64() * 264L, byte_count=264)
      }
    }
  }
}

///|
/// Read and decode `t.idx_buf[row * 24 ..]` directly into `t.eng_bufs` and the
/// in-memory Engram cache. Safe to call overlapped with DSpark GPU execution.
fn Tables::read_slot_into_eng(t : Tables, row : Int32) -> Unit raise {
  let raw = t.raw_buf
  let ibase = row * 24
  for j, f in t.files {
    let keys = t.cache_keys[j]
    let vals = t.cache_vals[j]
    let dst_buf = t.eng_bufs[j]
    let base = row * 12288 + t.rank * 6144
    for hi in 0..<12 {
      let row_id = t.idx_buf[ibase + 12 * j + hi]
      let slot = row_id & (ENGRAM_CACHE_SLOTS - 1)
      let dst = base + hi * 512
      let c_off = slot * 512
      if keys[slot] == row_id {
        vals.blit_to(dst_buf, len=512, src_offset=c_off, dst_offset=dst)
      } else {
        f.read_exactly_at(
          raw,
          destination_offset=0,
          byte_count=264,
          position=4096L + row_id.to_int64() * 264L,
        )
        let decoded = @model.decode_row(Bytes::from_array(raw[:]))
        for k, v in decoded {
          let u = v.reinterpret_as_uint()
          let q = (u + 0x7fffU + ((u >> 16) & 1U)) >> 16
          let lo = (q & 255U).to_byte()
          let hi_b = (q >> 8).to_byte()
          vals[c_off + k * 2] = lo
          vals[c_off + k * 2 + 1] = hi_b
          dst_buf[dst + k * 2] = lo
          dst_buf[dst + k * 2 + 1] = hi_b
        }
        keys[slot] = row_id
      }
    }
  }
}

///|
/// Warm both the Engram cache and row-0 staging buffer while the GPU runs DSpark.
fn Tables::warm_seed(t : Tables, tokens : Array[Int32]) -> Unit raise {
  if t.files.length() == 2 {
    t.prefetch_slot(tokens, 0)
    t.read_slot_into_eng(0)
  } else {
    ignore(t.prefetch(tokens))
  }
}

///|
/// Zero-allocation decode path: write Engram rows directly into the reusable
/// per-layer device staging buffers at `row * 12288 + rank * 6144`.
fn Tables::read_into_eng(
  t : Tables,
  indices : FixedArray[Int32],
  row : Int32,
) -> Unit raise {
  let raw = t.raw_buf
  for j, f in t.files {
    let keys = t.cache_keys[j]
    let vals = t.cache_vals[j]
    let dst_buf = t.eng_bufs[j]
    let base = row * 12288 + t.rank * 6144
    for hi in 0..<12 {
      let row_id = indices[12 * j + hi]
      let slot = row_id & (ENGRAM_CACHE_SLOTS - 1)
      let dst = base + hi * 512
      let c_off = slot * 512
      if keys[slot] == row_id {
        vals.blit_to(dst_buf, len=512, src_offset=c_off, dst_offset=dst)
      } else {
        f.read_exactly_at(
          raw,
          destination_offset=0,
          byte_count=264,
          position=4096L + row_id.to_int64() * 264L,
        )
        let decoded = @model.decode_row(Bytes::from_array(raw[:]))
        for k, v in decoded {
          let u = v.reinterpret_as_uint()
          let q = (u + 0x7fffU + ((u >> 16) & 1U)) >> 16
          let lo = (q & 255U).to_byte()
          let hi_b = (q >> 8).to_byte()
          vals[c_off + k * 2] = lo
          vals[c_off + k * 2 + 1] = hi_b
          dst_buf[dst + k * 2] = lo
          dst_buf[dst + k * 2 + 1] = hi_b
        }
        keys[slot] = row_id
      }
    }
  }
}

///|
fn Tables::read_rows(t : Tables, indices : FixedArray[Int32]) -> Bytes raise {
  let out = FixedArray::make(t.files.length() * 6144, b'\x00')
  let raw = FixedArray::make(264, b'\x00')
  for j, f in t.files {
    let keys = t.cache_keys[j]
    let vals = t.cache_vals[j]
    for hi in 0..<12 {
      let row_id = indices[12 * j + hi]
      let slot = row_id & (ENGRAM_CACHE_SLOTS - 1)
      let dst = j * 6144 + hi * 512
      let c_off = slot * 512
      if keys[slot] == row_id {
        vals.blit_to(out, len=512, src_offset=c_off, dst_offset=dst)
      } else {
        f.read_exactly_at(
          raw,
          destination_offset=0,
          byte_count=264,
          position=4096L + row_id.to_int64() * 264L,
        )
        let decoded = @model.decode_row(Bytes::from_array(raw[:]))
        for k, v in decoded {
          let u = v.reinterpret_as_uint()
          let q = (u + 0x7fffU + ((u >> 16) & 1U)) >> 16
          let lo = (q & 255U).to_byte()
          let hi_b = (q >> 8).to_byte()
          vals[c_off + k * 2] = lo
          vals[c_off + k * 2 + 1] = hi_b
          out[dst + k * 2] = lo
          out[dst + k * 2 + 1] = hi_b
        }
        keys[slot] = row_id
      }
    }
  }
  Bytes::from_array(out[:])
}

///|
async fn worker(g : GPU, t : Tables, port : String) -> Unit {
  let listener = @socket.TcpServer(
    @socket.Addr::parse("127.0.0.1:" + port),
    reuse_addr=true,
  )
  defer listener.close()
  println("second-stage ready")
  while true {
    let (c, _) = listener.accept()
    defer c.close()
    let history = []
    let mut pending : @device.OrderedKernelExecutor? = None
    defer (if pending is Some(q) { finish(q) catch { _ => () } })
    try {
      while history.length() < CAPACITY {
        let msg = c.read_exactly(8)
        let pos = history.length()
        let n = le(msg, 0)
        let head = le(msg, 4) == 1
        guard valid_chunk(pos, n) else { fail("invalid chunk") }
        let data = c.read_exactly(n * 4)
        let ids = Array::makei(n, fn(i) { le(data, 4 * i) })
        let remote = @buffer.Buffer()
        for id in ids {
          guard id >= 0 && id < 129280 else { fail("invalid step") }
          history.push(id)
          remote.write_bytesview(t.rows(history))
        }
        c.write(remote.to_bytes())
        let hidden = c.read_exactly(n * (40960 + 100))
        // Stage 1 of the preceding chunk runs while the peer computes
        // stage 0. Fence only before reusing the device activation buffers.
        if pending is Some(q) {
          pending = None
          finish(q)
        }
        g.put("x", hidden[:40960 * n].to_owned())
        g.put("mix", hidden[40960 * n:].to_owned())
        let q = g.submit(1, ids, pos, head)
        if head {
          finish(q)
          c.write(g.get("chosen"))
        } else {
          pending = Some(q)
        }
      }
    } catch {
      e =>
        if !e.to_string().contains("EndOfFile") &&
          !e.to_string().contains("ReaderClosed") {
          println("peer ended after \{history.length()} tokens: \{e}")
        }
    }
  }
}

///|
/// The next chunk can cross the wire before the second stage finishes.
/// Its Engram reply provides the pipeline's natural backpressure.
async fn advance(
  g : GPU,
  t : Tables,
  c : @socket.Tcp,
  history : Array[Int32],
  ids : Array[Int32],
  head : Bool,
  visual~ : Bytes = b"",
  spill~ : Bool = false,
  depth~ : Int32 = 40,
  ahead~ : Array[Int32] = [],
) -> Int32 {
  let n = ids.length()
  if g.tp >= 0 {
    let result = verify_rows(
      g,
      t,
      c,
      history,
      ids,
      head,
      visual~,
      depth~,
      ahead~,
      spill~,
    )
    return if head { result[result.length() - 1] } else { -1 }
  }
  let pos = history.length()
  let msg = @buffer.Buffer()
  msg.write_int_le(n)
  msg.write_int_le(if head { 1 } else { 0 })
  for id in ids {
    msg.write_int_le(id)
  }
  c.write(msg.to_bytes())
  let own = []
  for id in ids {
    history.push(id)
    own.push(t.rows(history))
  }
  let other = c.read_exactly(12288 * n)
  for j, l in [1, 14] {
    let b = @buffer.Buffer()
    for r, data in own {
      let off = r * 12288 + j * 6144
      b.write_bytesview(data[j * 6144:(j + 1) * 6144])
      b.write_bytesview(other[off:off + 6144])
    }
    g.put("eng\{l}", b.to_bytes())
  }
  finish(g.submit(0, ids, pos, false))
  let hidden = @buffer.Buffer()
  hidden.write_bytesview(
    g.buffers["x"].copy_to_host(0L, (n * 40960).to_int64()),
  )
  hidden.write_bytesview(
    g.buffers["mix"].copy_to_host(0L, (n * 100).to_int64()),
  )
  c.write(hidden.to_bytes())
  if !head {
    return -1
  }
  let token = le(c.read_exactly(4), 0)
  guard token >= 0 && token < 129280 else { fail("invalid next token") }
  token
}
