///|
fn read(path : String) -> Obj raise Failure {
  lib("pathlib").call("Path", [text(path)]).call("read_text", [])
}

///|
fn available() -> Obj raise Failure {
  let fields = read("/proc/meminfo").call("partition", [text("\nMemAvailable:")])
  builtin("int", [fields.idx(2).call("split", []).idx(0)])
}

///|
fn now() -> Obj raise Failure {
  lib("time").call("monotonic_ns", [])
}

///|
fn path(prefix : String) -> Obj raise Failure {
  text("/run-result/" + prefix + "-").add(
    builtin("str", [lib("os").call("getpid", [])]),
  )
}

///|
fn open(name : Obj, mode : String) -> Obj raise Failure {
  builtin("open", [name, text(mode), num(1)])
}

///|
fn write(log : Obj, row : Obj) -> Unit raise Failure {
  let line = lib("json").call("dumps", [row]).add(text("\n"))
  ignore(log.call("write", [line]))
}

///|
fn append(prefix : String, row : Obj) -> Unit raise Failure {
  let log = open(path(prefix).add(text(".jsonl")), "a")
  defer (ignore(log.call("close", [])) catch { Upstream => () })
  write(log, row)
}

///|
fn allocation(cuda : Obj, row : Obj) -> Unit raise Failure {
  row.put("allocated", cuda.call("memory_allocated", []))
  row.put("reserved", cuda.call("memory_reserved", []))
}

///|
fn history(cuda : Obj, on : Bool) -> Unit raise Failure {
  let options = dict([("enabled", if on { text("all") } else { none() })])
  if on {
    options.put("context", text("all"))
    options.put("stacks", text("python"))
    options.put("max_entries", num(4096))
  }
  ignore(cuda.attr("memory").call("_record_memory_history", [], kw=options))
}

///|
fn snapshot(cuda : Obj, name : Obj) -> Unit raise Failure {
  ignore(cuda.attr("memory").call("_dump_snapshot", [name]))
}

///|
fn warmup(
  torch : Obj,
  phase : Obj,
  desc : Obj,
  snap : Bool,
) -> Unit raise Failure {
  let cuda = torch.attr("cuda")
  let free = available()
  let rollup = read("/proc/self/smaps_rollup")
  let stats = cuda.call("memory_stats", [])
  let row = dict([
    ("phase", phase),
    ("desc", builtin("str", [desc])),
    ("time_ns", now()),
    ("available_kib", free),
  ])
  allocation(cuda, row)
  row.put("active", stats.call("get", [text("active_bytes.all.current")]))
  row.put(
    "inactive_split",
    stats.call("get", [text("inactive_split_bytes.all.current")]),
  )
  row.put("device_free", cuda.call("mem_get_info", []).idx(0))
  row.put("smaps_rollup", rollup)
  append("warmup", row)
  let low = retire_warmup(free.integer())
  if snap || low {
    let name = path("warmup")
      .add(text("-"))
      .add(phase)
      .add(text("-"))
      .add(builtin("str", [now()]))
      .add(text(".pickle"))
    snapshot(cuda, name)
  }
  if low {
    error("offline warmup probe stopped above 16 GiB host reserve")
  }
}

///|
fn collect(device : Obj) -> Unit raise Failure {
  ignore(device.call("synchronize", []))
  ignore(lib("gc").call("collect", []))
  ignore(device.call("empty_cache", []))
  trim_heap()
}

///|
fn current(cuda : Obj) -> Obj raise Failure {
  let rollup = read("/proc/self/smaps_rollup")
  let row = dict([("available_kib", available())])
  allocation(cuda, row)
  row.put("smaps_rollup", rollup)
  row
}

///|
fn release(torch : Obj, phase : Obj) -> Unit raise Failure {
  let cuda = torch.attr("cuda")
  let before = current(cuda)
  collect(torch.attr("accelerator"))
  let after = current(cuda)
  append(
    "warmup-release",
    dict([("phase", phase), ("before", before), ("after", after)]),
  )
}
