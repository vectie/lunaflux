///|
fn loader(torch : Obj, streamer : Obj) -> Obj raise Failure {
  let buffer = streamer
    .attr("file_streamer")
    .attr("file_streamer")
    .attr("requests_iterator")
    .attr("buffer")
  let log = open(path("loader-owner").add(text(".jsonl")), "x")
  dict([
    ("log", log),
    ("cuda", torch.attr("cuda")),
    ("buffer", buffer),
    ("live", builtin("list", [])),
    ("index", num(-1)),
  ])
}

///|
fn track(state : Obj, name : Obj, tensor : Obj) -> Obj raise Failure {
  let index = num(state.field("index").integer() + 1)
  let bytes = tensor.call("numel", []).integer() *
    tensor.call("element_size", []).integer()
  let owned = tensor.call("clone", [])
  state.put("index", index)
  state.put("name", name)
  state.put("bytes", num(bytes))
  if bytes >= 1048576 {
    let weak = lib("weakref").call("ref", [owned])
    let entry = builtin("list", [])
    for item in [index, name, num(bytes), weak] {
      ignore(entry.call("append", [item]))
    }
    ignore(state.field("live").call("append", [entry]))
  }
  owned
}

///|
fn loader_resumed(state : Obj) -> Unit raise Failure {
  let index = state.field("index").integer()
  if index % 128 != 0 && state.field("bytes").integer() < 67108864 {
    return
  }
  let live = builtin("list", [])
  let retained = builtin("list", [])
  for entry in all(state.field("live")) {
    if entry.idx(3).invoke([]).0 == none_ptr() {
      continue
    }
    ignore(live.call("append", [entry]))
    if entry.idx(0).integer() < index - 2 {
      ignore(retained.call("append", [entry.get(builtin("slice", [num(3)]))]))
    }
  }
  state.put("live", live)
  let rollup = read("/proc/self/smaps_rollup")
  let status = builtin("list", [])
  for line in all(read("/proc/self/status").call("splitlines", [flag(true)])) {
    for key in ["VmRSS:", "RssAnon:", "RssFile:", "RssShmem:"] {
      if line.call("startswith", [text(key)]).truth() {
        ignore(status.call("append", [line]))
        break
      }
    }
  }
  let cuda = state.field("cuda")
  let buffer = state.field("buffer")
  let row = dict([
    ("time_ns", now()),
    ("index", num(index)),
    ("name", state.field("name")),
    ("bytes", state.field("bytes")),
    ("gpu_allocated", cuda.call("memory_allocated", [])),
    ("gpu_reserved", cuda.call("memory_reserved", [])),
    ("retained_after_two_yields", retained),
    ("smaps_rollup", rollup),
    ("status", status),
  ])
  row.put("allocator", check(mallinfo()))
  row.put(
    "reader_buffer",
    dict([
      ("bytes", buffer.attr("nbytes")),
      ("address", builtin("int", [buffer.attr("ctypes").attr("data")])),
    ]),
  )
  if index % 1024 == 0 {
    let name = path("loader-maps")
      .add(text("-"))
      .add(builtin("str", [num(index)]))
      .add(text(".txt"))
    let log = open(name, "x")
    defer (ignore(log.call("close", [])) catch { Upstream => () })
    ignore(log.call("write", [read("/proc/self/smaps")]))
  }
  write(state.field("log"), row)
}

///|
fn complete(state : Obj) -> Unit raise Failure {
  write(
    state.field("log"),
    dict([
      ("complete", flag(true)),
      ("tensors", num(state.field("index").integer() + 1)),
    ]),
  )
}
