///|
/// Run only against the verified, private, immutable MOD4 directory. Bind
/// contiguous shard payloads once. No files are opened in the routed MLP.
priv struct GPU {
  pf : PrefillPlan
  dec : DecodePlan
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
  mut layer_id : Int32
  mut deferred_mix : String?
  mut collapsed_next : Bool
  mut roce_wait : Bool
  mut roce_since : UInt64
  mut peer_healthy : Bool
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
    block_x=if symbol == "lf_overlap_mix" {
      192
    } else if symbol.has_prefix("draft_correct_") ||
      (symbol.has_prefix("markov_bias_fp8_") && symbol != "markov_bias_fp8_0") {
      64
    } else if symbol.has_prefix("lf_prefetch_") {
      96
    } else if symbol.has_prefix("reduce_decode_") {
      512
    } else if symbol.has_prefix("gate_split4_") ||
      symbol.has_prefix("down_fused_hb") ||
      symbol == "pack_qb_lanes" ||
      symbol == "attend_tc16_fused" ||
      symbol == "attend_tc16_fused_fp8" {
      128
    } else if symbol == "tp_publish_bf16" ||
      symbol == "tp_publish_f32" ||
      symbol == "mix_bf16_dec_split16" ||
      symbol == "mix_split16" {
      32
    } else if symbol.has_prefix("transform") ||
      symbol.has_prefix("swiglu_transform") ||
      symbol == "pack_hx_e4_sh_down" ||
      symbol == "combine_tp_shared" ||
      symbol == "init_oa_shared" ||
      symbol.has_prefix("tp_sum_dec_finish_scatter") ||
      symbol == "tp_sum_dec_add" ||
      symbol.has_prefix("tp_sum_pack_") ||
      symbol.has_prefix("tp_sum_add_") ||
      symbol.has_prefix("tp_sum_bf16_pack_") ||
      symbol.has_prefix("tp_sum_bf16_add_") ||
      symbol.has_suffix("_mma32") ||
      symbol.has_suffix("_mma16") ||
      symbol.has_prefix("dequant_") ||
      symbol == "f16mv_router_96" ||
      symbol == "f16mv_mtp_gate_5" ||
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
fn GPU::scratch_rows(g : GPU) -> Int32 {
  if g.batch.enabled {
    PACKED_ROWS.max(g.pf.width)
  } else {
    g.pf.width
  }
}

///|
/// Each peer owns half of a 6144- or 25600-element BF16 row. One stripe
/// must fit in one of the two 8 MiB RoCE receive slots.
fn eng_span(key : String) -> Int32 {
  if key == "eng_out" {
    256
  } else {
    1024
  }
}

///|
fn GPU::init_scratch(g : GPU, rank : Int32) -> Unit raise {
  let width = g.scratch_rows()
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
  if g.tp >= 0 {
    for key in ["eng1", "eng14", "eng_out"] {
      let step = eng_span(key)
      let stride = if key == "eng_out" { 51200 } else { 12288 }
      for start = 0; start < width; start = start + step {
        g.view_slice(
          "\{key}/\{start}",
          key,
          start * stride,
          step.min(width - start) * stride,
        )
      }
    }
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
    g.buffer("mix_tmp", 16 * 6 * 25 * 4)
  }
  g.buffer("oa_sum", 20480 * width)
  if g.pf.fused_reduce {
    g.reduce_views()
  }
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
    g.buffer("tp_rx", 8)
    g.buffer("hx_down", 6 * 7 * 1152 * 2)
    if g.dec.split_kv > 1 || g.dec.tc_decode_attn {
      let kv_splits = g.dec.split_kv.max(4)
      g.buffer("kv_split_buf", 6 * kv_splits * 32 * 514 * 4)
    }
    for m in 0..<3 {
      g.buffer("mtp_ring\{m}", RING_BYTES)
    }
  }
  if g.batch.enabled {
    g.batch_views()
  }
  if g.pf.width > CHUNK {
    g.buffer("linear_kv", (g.pf.width + 128) * 1024)
    for part in 0..<(g.pf.width / CHUNK) {
      g.view_slice(
        "stripe\{part}",
        "oa_sum",
        part * CHUNK * 20480,
        CHUNK * 20480,
      )
    }
    if !g.batch.enabled {
      let b = @buffer.Buffer()
      for x in [0, 0, 0, CHUNK] {
        b.write_int_le(x)
      }
      g.buffer("half_rows", 16)
      g.put("half_rows", b.to_bytes())
    }
  }
  for rows in 1..<(CHUNK + 1) {
    g.view_slice("x\{rows}", "x", (rows - 1) * 40960, 40960)
    g.view_slice("mix\{rows}", "mix", (rows - 1) * 100, 100)
  }
  for i in 0..<(if g.tp >= 0 { 40 } else { 20 }) {
    g.buffer("window\{i}", RING_BYTES)
    if g.dec.fp8_kv {
      g.buffer("window_fp8_\{i}", 1024 * 608)
    }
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
    if g.dec.fp8_kv {
      g.buffer("cache_fp8_\{i}", rows * 608)
    }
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
