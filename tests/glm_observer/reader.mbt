// Keep yielded tensors independent. No staging tensor or file view survives
// beyond this callback except the storage held by the returned tensor.
///|
fn reader(torch : Obj, distributed : Obj, mapped : Obj) -> Obj raise Failure {
  if distributed.truth() {
    reject(1, "owned CPU reader requires local checkpoint files")
  }
  let dtype = lib("safetensors.torch").attr("_getdtype")
  let log = open(path("owned-reader").add(text(".jsonl")), "x")
  dict([
    ("torch", torch),
    ("cuda", torch.attr("cuda")),
    ("dtype", dtype),
    ("mapped", mapped),
    ("log", log),
    ("index", num(-1)),
  ])
}

///|
priv struct Entry {
  name : Obj
  meta : Obj
  begin : Int64
  end : Int64
}

///|
fn parts(file : Obj) -> Obj raise Failure {
  let length = file.call("seek", [num(0), num(2)]).integer()
  ignore(file.call("seek", [num(0)]))
  guard length >= 8 else {
    reject(2, "short safetensors header")
    return none()
  }
  let header = lib("builtins")
    .attr("int")
    .call("from_bytes", [file.call("read", [num(8)]), text("little")])
    .integer()
  guard valid_header(length, header) else {
    reject(1, "invalid safetensors header length")
    return none()
  }
  let meta = lib("json").call("loads", [file.call("read", [num(header)])])
  let entries : Array[Entry] = []
  for name in all(meta) {
    if name.call("__eq__", [text("__metadata__")]).truth() {
      continue
    }
    let item = meta.get(name)
    let offsets = item.field("data_offsets")
    let begin = offsets.idx(0).integer()
    let end = offsets.idx(1).integer()
    if begin < 0 || end < begin {
      reject(1, "invalid tensor offsets")
    }
    if end > length - 8 - header {
      short_read(name)
    }
    entries.push({ name, meta: item, begin, end, })
  }
  entries.sort_by((l, r) => {
    let order = l.begin.compare(r.begin)
    if order == 0 {
      l.end.compare(r.end)
    } else {
      order
    }
  })
  let list = builtin("list", [])
  for entry in entries {
    let item = dict([
      ("name", entry.name),
      ("meta", entry.meta),
      ("offset", num(8 + header + entry.begin)),
      ("size", num(entry.end - entry.begin)),
    ])
    ignore(list.call("append", [item]))
  }
  list
}

///|
fn short_read(name : Obj) -> Unit raise Failure {
  ignore(error_obj(2, text("short tensor read: ").add(name).0))
  raise Upstream
}

///|
fn tensor_snapshot(
  state : Obj,
  phase : String,
  item : Obj,
) -> Unit raise Failure {
  let rollup = read("/proc/self/smaps_rollup")
  let cuda = state.field("cuda")
  let row = dict([
    ("index", state.field("index")),
    ("phase", text(phase)),
    ("name", item.field("name")),
    ("bytes", item.field("size")),
    ("time_ns", now()),
    ("gpu_allocated", cuda.call("memory_allocated", [])),
    ("gpu_reserved", cuda.call("memory_reserved", [])),
    ("smaps_rollup", rollup),
  ])
  write(state.field("log"), row)
}

///|
fn tail_view(view : Obj, start : Int64) -> Obj raise Failure {
  view.get(builtin("slice", [num(start), none()]))
}

///|
fn tensor(state : Obj, file : Obj, item : Obj) -> Obj raise Failure {
  let idx = state.field("index").integer() + 1
  state.put("index", num(idx))
  let size = item.field("size").integer()
  let offset = item.field("offset").integer()
  let large = size >= 67108864L
  if large {
    tensor_snapshot(state, "before_read", item)
  }
  let torch = state.field("torch")
  let meta = item.field("meta")
  let dtype = state.field("dtype").invoke([meta.field("dtype")])
  let shape = meta.field("shape")
  let value = if size == 0 {
    torch.call(
      "empty",
      [shape],
      kw=dict([("dtype", dtype), ("device", text("cpu"))]),
    )
  } else if state.field("mapped").truth() {
    let mmap = lib("mmap")
    let unit = mmap.attr("ALLOCATIONGRANULARITY").integer()
    let (base, length, skip) = mapping(offset, size, unit)
    let opts = dict([
      ("access", mmap.attr("ACCESS_COPY")),
      ("offset", num(base)),
    ])
    let data = mmap.call(
      "mmap",
      [file.call("fileno", []), num(length)],
      kw=opts,
    )
    let view = tail_view(builtin("memoryview", [data]), skip)
    torch
    .call("frombuffer", [view], kw=dict([("dtype", dtype)]))
    .call("reshape", [shape])
  } else {
    let opts = dict([("dtype", torch.attr("uint8")), ("device", text("cpu"))])
    let raw = torch.call("empty", [num(size)], kw=opts)
    let view = builtin("memoryview", [raw.call("numpy", [])])
    ignore(file.call("seek", [num(offset)]))
    let mut pos = 0L
    while pos < size {
      let frame = mark()
      defer pop(frame)
      let count = file.call("readinto", [tail_view(view, pos)])
      if !count.truth() {
        short_read(item.field("name"))
      }
      pos += count.integer()
    }
    raw.call("view", [dtype]).call("reshape", [shape])
  }
  if large {
    tensor_snapshot(state, "before_consumer", item)
  }
  let pair = builtin("list", [])
  for field in [item.field("name"), value] {
    ignore(pair.call("append", [field]))
  }
  builtin("tuple", [pair])
}

///|
fn returned(state : Obj, item : Obj) -> Unit raise Failure {
  if state.field("index").integer() % 128 == 0 ||
    item.field("size").integer() >= 67108864 {
    tensor_snapshot(state, "consumer_returned", item)
  }
}
