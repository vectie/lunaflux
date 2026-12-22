///|
/// Run only against the verified, private, immutable MOD4 directory. Bind
/// contiguous shard payloads once. No files are opened in the routed MLP.
priv struct GPU {
  lanes : Array[Map[String, @device.KernelArgument]]
  mut tier : @tier.Pool?
  large : FixedArray[Bool]
  mut book : @lease.Book?
  recovery : Bytes
  step : @async.Mutex
  ingress : Ingress
  prefill : PrefillTurns
  batch : Batch
  share : DecodeShare
  mut lane : Int32
  split_k : Bool
  tp : Int32
  mut channel : @socket.Tcp?
  ctx : @device.Context
  stream : @device.Stream
  image : @device.Module
  functions : Map[String, @device.Function]
  memory : Array[@device.Allocation]
  regions : Map[String, @device.KernelArgument]
  launches : Array[@device.OrderedKernelLaunch]
  graphs : Map[String, @device.OrderedKernelExecutor]
  mut rows : Int32
  mut token : String
  mut shard : String
  buffers : Map[String, @device.Allocation]
  bits : Map[String, Int32]
}

///|
fn GPU::close(g : GPU) -> Unit {
  if g.tier is Some(pool) {
    pool.close()
  }
  for _, q in g.graphs {
    q.close() catch {
      _ => ()
    }
  }
  for _, f in g.functions {
    f.close() catch {
      _ => ()
    }
  }
  for a in g.memory {
    a.close() catch {
      _ => ()
    }
  }
  g.image.close() catch {
    _ => ()
  }
  g.stream.close() catch {
    _ => ()
  }
  g.ctx.close() catch {
    _ => ()
  }
}

///|
fn GPU::allocate(g : GPU, size : Int64) -> @device.Allocation raise {
  let a = g.ctx.allocate(size)
  g.memory.push(a)
  a
}

///|
fn region(
  a : @device.Allocation,
  offset : Int64,
  size : Int64,
) -> @device.KernelArgument raise {
  @device.KernelArgument::device_region(
    a,
    offset~,
    byte_count=size,
    alignment=2L,
  )
}

///|
fn GPU::buffer(g : GPU, name : String, n : Int32) -> Unit raise {
  let a = g.allocate(n.to_int64())
  g.buffers[name] = a
  g.regions[name] = region(a, 0L, n.to_int64())
}

///|
fn GPU::view_slice(
  g : GPU,
  name : String,
  src : String,
  off : Int32,
  n : Int32,
) -> Unit raise {
  g.regions[name] = region(g.buffers[src], off.to_int64(), n.to_int64())
}

///|
fn GPU::put(g : GPU, name : String, b : Bytes) -> Unit raise {
  g.buffers[name].copy_from_host(b, 0L, 0L, b.length().to_int64())
}

///|
fn GPU::get(g : GPU, name : String) -> Bytes raise {
  let a = g.buffers[name]
  a.copy_to_host(0L, a.byte_count())
}

///|
fn GPU::run(
  g : GPU,
  symbol : String,
  blocks : Int32,
  args : Array[String],
  slots~ : Int32 = 1,
  reuse~ : Int32 = 1,
  back~ : Bool = false,
) -> Unit raise {
  if g.batch.second >= 0 && g.rows == PACKED_ROWS && separate_state(symbol) {
    g.emit(symbol, blocks, args, CHUNK, slots, false)
    g.emit(symbol, blocks, args, CHUNK, slots, true)
  } else {
    g.emit(symbol, blocks, args, (g.rows + reuse - 1) / reuse, slots, back)
  }
}

///|
fn GPU::emit(
  g : GPU,
  symbol : String,
  blocks : Int32,
  args : Array[String],
  height : Int32,
  slots : Int32,
  back : Bool,
) -> Unit raise {
  let f = match g.functions.get(symbol) {
    Some(f) => f
    None => {
      let f = g.image.load_function(@utf8.encode(symbol))
      g.functions[symbol] = f
      f
    }
  }
  let dims = @device.KernelLaunchDimensions::new(
    grid_x=blocks,
    grid_y=height,
    grid_z=slots,
    block_x=if symbol.has_prefix("transform") ||
      symbol.has_prefix("swiglu_transform") ||
      symbol == "combine_tp_shared" ||
      symbol.has_prefix("tp_sum_pack_") ||
      symbol.has_prefix("tp_sum_add_") ||
      symbol.has_suffix("_mma32") ||
      symbol.has_suffix("_mma16") ||
      symbol.has_prefix("dequant_") ||
      symbol == "f16mv_router_96" ||
      symbol.has_prefix("mat_") {
      128
    } else {
      256
    },
    block_y=1,
    block_z=1,
    shared_memory_bytes=0,
  )
  let params = []
  for key in args {
    let key = if key == "token" { g.token } else { key }
    let arg = if back {
      g.back_arg(key)
    } else if g.large[g.lane] &&
      (key.has_prefix("keys") || key.has_prefix("cache")) {
      g.regions.get(key)
    } else {
      match g.lanes[g.lane].get(key) {
        Some(p) => Some(p)
        None => g.regions.get(key)
      }
    }
    guard arg is Some(p) else { fail("missing tensor: " + key) }
    params.push(p)
  }
  g.launches.push(
    @device.OrderedKernelLaunch::new(
      f,
      dims,
      @device.KernelArguments::new(params[:]),
    ),
  )
}

///|
fn read(file : @root.ApprovedFile, pos : Int64, n : Int32) -> Bytes raise {
  let b = FixedArray::make(n, b'\x00')
  file.read_exactly_at(b, destination_offset=0, byte_count=n, position=pos)
  Bytes::from_array(b[:])
}

///|
fn le(b : Bytes, i : Int32) -> Int32 {
  b[i].to_int() |
  (b[i + 1].to_int() << 8) |
  (b[i + 2].to_int() << 16) |
  (b[i + 3].to_int() << 24)
}

///|
fn GPU::load_shard(
  g : GPU,
  file : @root.ApprovedFile,
  size : Int64,
  layer : Int32,
) -> Unit raise {
  guard file.stamp().byte_count() == size else { fail("modified shard size") }
  let n = le(read(file, 0L, 8), 0)
  guard n > 0 && n < 33554432 else { fail("corrupt header size") }
  let start = 8L + n.to_int64()
  guard @json.parse(@utf8.decode(read(file, 8L, n))) is Object(entries) else {
    fail("header")
  }
  let cuts : Array[(Int64, String, Int32, Int32)] = []
  let offsets : Map[String, Int64] = Map([])
  let mut total = 0L
  for key, t in entries {
    if !(g.tp == 0 && is_vision_tensor(key)) &&
      !key.has_prefix("layers.") &&
      key != "embed.weight" &&
      key != "norm.weight" &&
      !key.has_prefix("head.") &&
      !(g.tp >= 0 && key.has_prefix("mtp.")) {
      continue
    }
    guard t is { "data_offsets": [Number(lo, ..), Number(hi, ..)], .. } &&
      hi > lo &&
      hi.to_int64() <= size - start &&
      lo >= 0.0 &&
      hi - lo <= 2147483647.0 else {
      fail("invalid tensor extent")
    }
    let len = (hi - lo).to_int()
    let is_row_half = g.tp >= 0 &&
      (
        (
          key.contains(".ffn.") &&
          key.contains(".w2.") &&
          key.has_suffix(".trellis")
        ) ||
        key.has_suffix(".engram.wkv.weight") ||
        key.has_suffix(".markov_w2.weight")
      )
    let strip = if g.tp >= 0 &&
      (
        (
          key.contains(".ffn.") &&
          !key.contains(".w2.") &&
          key.has_suffix(".trellis")
        ) ||
        key == "head.trellis"
      ) {
      guard t
        is { "shape": [Number(kt, ..), Number(nt, ..), Number(w, ..)], .. } &&
        kt > 0.0 &&
        nt.to_int() % 16 == 0 &&
        kt * nt * w * 2.0 == hi - lo else {
        fail("invalid TP tile extent")
      }
      len / (2 * kt.to_int())
    } else if is_row_half {
      -1
    } else {
      0
    }
    cuts.push((lo.to_int64(), key, len, strip))
    total += ((if strip != 0 { len / 2 } else { len }).to_int64() + 15L) & -16L
  }
  let span = if g.tp < 0 { size - start } else { total }
  let a = g.allocate(span)
  let mut pos = 0L
  let block = FixedArray::make(16777216, b'\x00')
  if g.tp >= 0 {
    // EXL3 is [K/16,N/16,words]. Selecting halves of the entire file
    // would split K and invalidate the 128-column post transform.
    cuts.sort_by(fn(a, b) { a.0.compare(b.0) })
    for (off, key, len, strip) in cuts {
      offsets[key] = pos
      if strip == -1 {
        // Row-sharded w2.trellis: contiguous half along K (K/2 = 1152 = 9*128).
        let half = len / 2
        let base_off = start + off + (g.tp * half).to_int64()
        let mut consumed = 0
        while consumed < half {
          let take = (half - consumed).min(block.length())
          file.read_exactly_at(
            block,
            destination_offset=0,
            byte_count=take,
            position=base_off + consumed.to_int64(),
          )
          g.ctx.copy_from_fixed_host(a, block, 0L, pos, take.to_int64())
          pos += take.to_int64()
          consumed += take
        }
        pos = (pos + 15L) & -16L
        continue
      }
      let mut consumed = 0
      let step = if strip == 0 {
        block.length()
      } else {
        block.length() / (strip * 2) * (strip * 2)
      }
      guard step > 0 else { fail("TP strip too large") }
      while consumed < len {
        let take = (len - consumed).min(step)
        file.read_exactly_at(
          block,
          destination_offset=0,
          byte_count=take,
          position=start + off + consumed.to_int64(),
        )
        if strip > 0 {
          for i in 0..<(take / (strip * 2)) {
            block.blit_to(
              block,
              len=strip,
              src_offset=(2 * i + g.tp) * strip,
              dst_offset=i * strip,
            )
          }
        }
        let kept = if strip == 0 { take } else { take / 2 }
        g.ctx.copy_from_fixed_host(a, block, 0L, pos, kept.to_int64())
        pos += kept.to_int64()
        consumed += take
      }
      pos = (pos + 15L) & -16L
    }
  } else {
    while pos < size - start {
      let len = (size - start - pos).min(block.length().to_int64()).to_int()
      file.read_exactly_at(
        block,
        destination_offset=0,
        byte_count=len,
        position=start + pos,
      )
      g.ctx.copy_from_fixed_host(a, block, 0L, pos, len.to_int64())
      pos += len.to_int64()
    }
  }
  g.regions["shard\{layer}"] = region(a, 0L, span)
  let shapes : Map[String, (Int32, Int32, Int32)] = Map([])
  for key, t in entries {
    // Shards group tensors by byte budget. Engram 1 lives in shard 0.
    if !(g.tp == 0 && is_vision_tensor(key)) &&
      !key.has_prefix("layers.") &&
      key != "embed.weight" &&
      key != "norm.weight" &&
      !key.has_prefix("head.") &&
      !(g.tp >= 0 && key.has_prefix("mtp.")) {
      continue
    }
    guard t is { "data_offsets": [Number(lo, ..), Number(hi, ..)], .. } else {
      fail("offsets")
    }
    if g.tp < 0 {
      offsets[key] = lo.to_int64()
    }
    if g.tp == 0 && is_vision_tensor(key) {
      check_vision_tensor(key, t)
    }
    if !key.has_suffix(".trellis") {
      let reg_len = if g.tp >= 0 &&
        (
          key.has_suffix(".engram.wkv.weight") ||
          key.has_suffix(".markov_w2.weight")
        ) {
        (hi - lo).to_int64() / 2L
      } else {
        (hi - lo).to_int64()
      }
      g.regions[key] = region(a, offsets[key], reg_len)
    }
    if key.has_suffix(".trellis") {
      guard t is { "shape": [Number(k, ..), Number(m, ..), Number(w, ..)], .. } else {
        fail("EXL3 shape")
      }
      let name = key[:key.length() - 8].to_owned()
      shapes[name] = (k.to_int() * 16, m.to_int() * 16, w.to_int())
    }
  }
  // Validate the checkpoint layout once before handing offsets to CUDA.
  fn table(
    id : String,
    keys : Array[String],
    k : Int32,
    n : Int32,
  ) -> Unit raise {
    let data = @buffer.Buffer()
    let mut first_hb = 0
    for j, key in keys {
      if key == "" {
        data.write_int64_le(-1L)
        data.write_int64_le(0L)
        data.write_int64_le(0L)
        data.write_int64_le(0L)
        continue
      }
      let down = keys.length() > 8 && j % 3 == 2
      let (kin, nout) = if down { (n, k) } else { (k, n) }
      guard shapes.get(key) is Some((a, b, w)) &&
        a == kin &&
        b == nout &&
        (w == 40 || w == 48 || w == 64 || w == 80 || w == 96) else {
        fail("unexpected matrix " + key)
      }
      if first_hb == 0 {
        first_hb = w / 8
      }
      for
        (suffix, bytes) in [
          (".trellis", kin * nout / 128 * w),
          (".suh", kin * 2),
          (".svh", nout * 2),
        ] {
        let name = key + suffix
        guard offsets.get(name) is Some(off) &&
          entries.get(name)
          is Some({ "data_offsets": [Number(lo, ..), Number(hi, ..)], .. }) &&
          (hi - lo).to_int64() == bytes.to_int64() else {
          fail("invalid matrix extent " + name)
        }
        data.write_int64_le(off)
      }
      data.write_int64_le((w / 8).to_int64())
    }
    g.bits[id] = first_hb
    g.buffer(id, data.length())
    g.put(id, data.to_bytes())
  }
  fn build_mtp_tables(m : Int32) -> Unit raise {
    let mp = "mtp.\{m}."
    let ma = mp + "attn."
    let mf = mp + "ffn."
    let mkeys = []
    for i in 0..<385 {
      if i < 128 {
        for suffix in ["w1", "w3", "w2"] {
          mkeys.push(mf + "experts.\{i}." + suffix)
        }
      } else if i == 384 {
        for suffix in ["w1", "w3", "w2"] {
          mkeys.push(mf + "shared_experts." + suffix)
        }
      } else {
        mkeys.push("")
        mkeys.push("")
        mkeys.push("")
      }
    }
    table(mf, mkeys, 5120, 2304)
    let mslices = Array::makei(8, fn(i) { ma + "wo_a.slice.\{i}" })
    table(ma + "wo_a", mslices, 4096, 1024)
    for
      (key, k, n) in [
        ("wq_a", 5120, 1280),
        ("wq_b", 1280, 32768),
        ("wkv", 5120, 512),
        ("wo_b", 8192, 5120),
      ] {
      table(ma + key, [ma + key], k, n)
    }
  }
  if layer < 40 {
    let p = "layers.\{layer}."
    let a = p + "attn."
    let f = p + "ffn."
    let keys = []
    for i in 0..<385 {
      let prefix = if i == 384 {
        f + "shared_experts."
      } else {
        f + "experts.\{i}."
      }
      for suffix in ["w1", "w3", "w2"] {
        keys.push(prefix + suffix)
      }
    }
    table(f, keys, 5120, 2304)
    let slices = Array::makei(8, fn(i) { a + "wo_a.slice.\{i}" })
    table(a + "wo_a", slices, 4096, 1024)
    for
      (key, k, n) in [
        ("wq_a", 5120, 1280),
        ("wq_b", 1280, 32768),
        ("wkv", 5120, 512),
        ("wo_b", 8192, 5120),
      ] {
      table(a + key, [a + key], k, n)
    }
    if index_layer(layer) {
      let name = a + "indexer.wq_b"
      table(name, [name], 1280, 4096)
    }
    if layer == 39 {
      table("head", ["head"], 5120, 129280)
      if g.tp >= 0 {
        table("mtp.0.main_proj", ["mtp.0.main_proj"], 15360, 5120)
        build_mtp_tables(0)
      }
    }
  } else if layer == 40 && g.tp >= 0 {
    build_mtp_tables(1)
    build_mtp_tables(2)
  }
  println("loaded layer=\{layer} bytes=\{span}")
}

///|
fn GPU::init_scratch(g : GPU, rank : Int32) -> Unit raise {
  let width = if g.batch.enabled { PACKED_ROWS } else { CHUNK }
  for
    (name, bytes) in [
      ("visual", ROW_BYTES),
      ("token0", 16),
      ("token1", 16),
      ("token2", 16),
      ("x", 40960),
      ("mix", 100),
      ("in", 10240),
      ("out", 10240),
      ("qa", 2560),
      ("q", 65536),
      ("kv", 1024),
      ("scores", 1024),
      ("pooled", 1024),
      ("attention", 65536),
      ("oa", 16384),
      ("router", 384 * 4),
      ("ids", 24),
      ("prob", 24),
      ("gu", 14 * 4608),
      ("hx", 14 * 5120 * (if g.tp >= 0 { 2 } else { 4 })),
      ("act", 7 * 4608),
      ("partial", 71680),
      ("eng1", 12288),
      ("eng14", 12288),
      ("eng_out", 51200),
      ("ik", 256),
      ("iq", 8192),
      ("iw", 64),
      ("sel", 512 * 4),
      ("list", 2048 * 4),
    ] {
    g.buffer(name, bytes * width)
  }
  g.buffer("score", CAPACITY * 4 * 32)
  g.buffer("maxima", CAPACITY / 8 * 4 * 32)
  for s in 0..<(width / 32) {
    g.view_slice("token1_s\{s}", "token1", s * 32 * 16, 32 * 16)
    g.view_slice("token2_s\{s}", "token2", s * 32 * 16, 32 * 16)
    g.view_slice("iq_s\{s}", "iq", s * 32 * 8192, 32 * 8192)
    g.view_slice("iw_s\{s}", "iw", s * 32 * 64, 32 * 64)
    g.view_slice("sel_s\{s}", "sel", s * 32 * 512 * 4, 32 * 512 * 4)
    g.view_slice("list_s\{s}", "list", s * 32 * 2048 * 4, 32 * 2048 * 4)
  }
  g.buffer("head_out", if g.tp >= 0 { 129280 * 6 } else { 258560 * 6 })
  // Grouped experts use the split workspace even when dense splitting is off.
  if g.tp >= 0 {
    g.buffer("split", 6 * 7 * 4 * 5120 * 4)
    g.view_slice("shared_split", "split", 1548288, 1892352)
    g.buffer("mix_tmp", 2 * 6 * 25 * 4)
  }
  g.buffer("oa_sum", 20480 * width)
  g.buffer("link", 32)
  g.buffer("chosen", if g.tp >= 0 { 6 * 4 } else { 4 })
  g.buffer("best_val", 6 * 4)
  g.buffer("u_eid", (width * 6 + 1) * 4)
  g.buffer("u_count", (width * 6 + 1) * 4)
  g.buffer("u_slots", (width * 6 + 1) * 32)
  if g.tp >= 0 {
    g.buffer("cap", width * 3 * 5120 * 2)
    g.buffer("mtp_main", width * 5120 * 2)
    g.buffer("mtp_hx", width * 15360 * 2)
    g.buffer("mtp_dkv", 5 * 512 * 2)
    g.buffer("mtp_token", 5 * 4 * 4)
    g.buffer("mtp_ids", (6 + 5) * 4)
    for m in 0..<3 {
      g.buffer("mtp_ring\{m}", RING_BYTES)
    }
  }
  if g.batch.enabled {
    g.batch_views()
  }
  for rows in 1..<(CHUNK + 1) {
    g.view_slice("x\{rows}", "x", (rows - 1) * 40960, 40960)
    g.view_slice("mix\{rows}", "mix", (rows - 1) * 100, 100)
  }
  for i in 0..<(if g.tp >= 0 { 40 } else { 20 }) {
    g.buffer("window\{i}", RING_BYTES)
  }
  for
    i in (if g.tp >= 0 {
      [2, 8, 14, 20]
    } else if rank == 0 {
      [2, 8, 14]
    } else {
      [20]
    }) {
    let rows = if i != 20 { CAPACITY / 2 } else { CAPACITY }
    g.buffer("cache\{i}", rows * 1024)
    g.buffer("keys\{i}", rows * 256)
    g.buffer("carry\{i}", CARRY_BYTES)
  }
}

///|
#derive(FromJson)
priv struct Entry {
  path : String
  sha256 : String
  size : Int64
}

///|
#derive(FromJson)
priv struct Manifest {
  files : Array[Entry]
}

///|
fn model_files(root : @root.ApprovedRoot) -> Map[String, Entry] raise {
  let manifest = root.open_file(
    @root.ApprovedRelativeLocator::new(
      "cake-input/lunanexa-source-manifest.json",
    ),
  )
  defer manifest.close()
  let doc : Manifest = @json.from_json(
    @json.parse(
      @utf8.decode(manifest.read_immutable_snapshot(maximum_bytes=16777216L)),
    ),
  )
  let ordered = StringBuilder()
  let entries = Map([])
  for f in doc.files {
    ordered.write_string("\{f.sha256}/\{f.size}\n")
    entries[f.path] = f
  }
  let id = @crypto.bytes_to_hex_string(
    @crypto.sha256(@utf8.encode(ordered.to_string())),
  )
  let marker = root.open_file(
    @root.ApprovedRelativeLocator::new("cake-store/" + id + ".ready"),
  )
  defer marker.close()
  guard marker.read_immutable_snapshot(maximum_bytes=64L) == @utf8.encode(id) else {
    fail("unpublished LunaCake store")
  }
  entries
}

///|
fn GPU::load(
  g : GPU,
  root : @root.ApprovedRoot,
  files : Map[String, Entry],
  rank : Int32,
) -> Unit raise {
  for
    l in (if g.tp >= 0 { 0 } else { 20 * rank })..<(if g.tp >= 0 {
      41
    } else {
      20 * rank + 20
    }) {
    let pad = if l < 9 { "0" } else { "" }
    let name = "model-000\{pad}\{l+1}-of-00041.safetensors"
    guard files.get(name) is Some(entry) else { fail(name) }
    let file = root.open_file(
      @root.ApprovedRelativeLocator::new("cake-store/" + entry.sha256),
    )
    defer file.close()
    g.load_shard(file, entry.size, l)
  }
}
