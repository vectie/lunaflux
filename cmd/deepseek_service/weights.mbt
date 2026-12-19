///|
/// Run only against the verified, private, immutable MOD4 directory. Bind
/// contiguous shard payloads once. No files are opened in the routed MLP.
priv struct GPU {
  ctx : @device.Context
  stream : @device.Stream
  image : @device.Module
  functions : Map[String, @device.Function]
  memory : Array[@device.Allocation]
  regions : Map[String, @device.KernelArgument]
  shapes : Map[String, String]
  buffers : Map[String, @device.Allocation]
}

///|
fn GPU::close(g : GPU) -> Unit {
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
    grid_y=1,
    grid_z=1,
    block_x=if symbol.has_prefix("mat_") { 128 } else { 256 },
    block_y=1,
    block_z=1,
    shared_memory_bytes=0,
  )
  let params = []
  for key in args {
    guard g.regions.get(key) is Some(p) else { fail("missing tensor: " + key) }
    params.push(p)
  }
  f.launch_synchronous(dims, @device.KernelArguments::new(params[:]), g.stream)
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
  let a = g.allocate(size - start)
  let mut pos = 0L
  let block = FixedArray::make(16777216, b'\x00')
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
  for key, t in entries {
    // Shards group tensors by byte budget. Engram 1 lives in shard 0.
    if !key.has_prefix("layers.") &&
      key != "embed.weight" &&
      key != "norm.weight" &&
      !key.has_prefix("head.") {
      continue
    }
    guard t is { "data_offsets": [Number(lo, ..), Number(hi, ..)], .. } else {
      fail("offsets")
    }
    g.regions[key] = region(a, lo.to_int64(), (hi - lo).to_int64())
    if key.has_suffix(".trellis") {
      guard t is { "shape": [Number(k, ..), Number(m, ..), Number(w, ..)], .. } else {
        fail("EXL3 shape")
      }
      let name = key[:key.length() - 8].to_owned()
      g.shapes[name] = "mat_\{k.to_int()*16}_\{m.to_int()*16}_\{w.to_int()}"
    }
  }
  println("loaded layer=\{layer} bytes=\{size}")
}

///|
fn GPU::init_scratch(g : GPU) -> Unit raise {
  for
    (name, bytes) in [
      ("token", 16),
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
      ("router", 768),
      ("ids", 24),
      ("prob", 24),
      ("gate", 4608),
      ("up", 4608),
      ("act", 4608),
      ("partial", 71680),
      ("eng", 12288),
      ("eng_out", 51200),
      ("head_out", 258560),
    ] {
    g.buffer(name, bytes)
  }
  for i in 0..<8 {
    g.view_slice("o_in\{i}", "attention", i * 8192, 8192)
    g.view_slice("o_out\{i}", "oa", i * 2048, 2048)
  }
  for j in 0..<7 {
    g.view_slice("part\{j}", "partial", j * 10240, 10240)
  }
  for i in 0..<20 {
    g.buffer("window\{i}", 128 * 1024)
  }
  for i in [2, 8, 14, 20] {
    g.buffer("cache\{i}", 512 * 1024)
    g.buffer("carry\{i}", 4096)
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
  g.init_scratch()
  for l in (20 * rank)..<(20 * rank + 20) {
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
