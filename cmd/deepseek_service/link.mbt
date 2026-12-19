///|
priv struct Tables {
  files : Array[@root.ApprovedFile]
  map : Bytes
  profile : @model.Profile
  split : Array[Int32]
  rank : Int32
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
  errdefer (for f in tables {
    f.close()
  })
  for j, l in p.engram_layer_ids {
    let f = root.open_file(
      @root.ApprovedRelativeLocator::new("engram/engram-l\{l}-r\{rank}of2.bin"),
    )
    tables.push(f)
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
  { files: tables, map: lookup, profile: p, split, rank, }
}

///|
fn Tables::rows(t : Tables, tokens : Array[Int32]) -> Bytes raise {
  let b = @buffer.Buffer()
  for j, f in t.files {
    let ids = t.profile.engram_rows(t.map, j, tokens[:])
    let offset = if t.rank == 0 { 0 } else { t.split[j] }
    for h in (12 * t.rank)..<(12 * t.rank + 12) {
      let data = read(f, 4096L + (ids[h] - offset).to_int64() * 264L, 264)
      for v in @model.decode_row(data) {
        let u = v.reinterpret_as_uint()
        let q = (u + 0x7fffU + ((u >> 16) & 1U)) >> 16
        b.write_byte((q & 255U).to_byte())
        b.write_byte((q >> 8).to_byte())
      }
    }
  }
  b.to_bytes()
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
    try {
      while history.length() < 512 {
        let msg = c.read_exactly(8)
        let id = le(msg, 0)
        let pos = history.length()
        guard pos == le(msg, 4) && id >= 0 && id < 129280 else {
          fail("invalid step")
        }
        history.push(id)
        c.write(t.rows(history))
        let hidden = c.read_exactly(40960 + 100)
        g.put("x", hidden[:40960].to_owned())
        g.put("mix", hidden[40960:].to_owned())
        g.step(1, id, pos, [])
        let result = @buffer.Buffer()
        result.write_int_le(g.next_token())
        c.write(result.to_bytes())
      }
    } catch {
      e =>
        if e.to_string().contains("EndOfFile") == false {
          println("peer ended after \{history.length()} tokens: \{e}")
        }
    }
  }
}

///|
async fn advance(
  g : GPU,
  t : Tables,
  c : @socket.Tcp,
  history : Array[Int32],
) -> Int32 {
  let id = history[history.length() - 1]
  let pos = history.length() - 1
  let msg = @buffer.Buffer()
  msg.write_int_le(id)
  msg.write_int_le(pos)
  c.write(msg.to_bytes())
  let own = t.rows(history)
  let other = c.read_exactly(12288)
  let both = []
  for j in 0..<2 {
    let b = @buffer.Buffer()
    b.write_bytesview(own[j * 6144:(j + 1) * 6144])
    b.write_bytesview(other[j * 6144:(j + 1) * 6144])
    both.push(b.to_bytes())
  }
  g.step(0, id, pos, both)
  let hidden = @buffer.Buffer()
  hidden.write_bytesview(g.get("x"))
  hidden.write_bytesview(g.get("mix"))
  c.write(hidden.to_bytes())
  let token = le(c.read_exactly(4), 0)
  guard token >= 0 && token < 129280 else { fail("invalid next token") }
  token
}
