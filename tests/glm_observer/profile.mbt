///|
fn record(state : Obj, phase : Obj, allocator : Bool) -> Int64 raise Failure {
  let free = available()
  let rollup = read("/proc/self/smaps_rollup")
  let row = dict([
    ("phase", phase),
    ("time_ns", now()),
    ("available_kib", free),
    ("smaps_rollup", rollup),
  ])
  if allocator {
    let cuda = state.field("cuda")
    allocation(cuda, row)
    row.put("peak", cuda.call("max_memory_allocated", []))
  }
  let lock = state.field("lock")
  ignore(lock.call("acquire", []))
  defer (ignore(lock.call("release", [])) catch { Upstream => () })
  let count = state.field("events").integer()
  if count < 4096 {
    write(state.field("log"), row)
    state.put("events", num(count + 1))
  }
  free.integer()
}

///|
fn boundary(state : Obj, phase : Obj, after : Bool) -> Unit raise Failure {
  if after && state.field("release").truth() {
    ignore(record(state, text("release_before:").add(phase), true))
    collect(state.field("cuda"))
  }
  state.put("phase", phase)
  if retire_dummy(record(state, phase, true)) {
    snapshot(
      state.field("cuda"),
      state.field("path").add(text("-headroom.pickle")),
    )
    error("dummy-profile probe retired above 16 GiB host reserve")
  }
}

///|
fn watch(state : Obj) -> Unit raise Failure {
  let stop = state.field("stop")
  let interval = check(double_ptr(0.1))
  for ;; {
    let frame = mark()
    defer pop(frame)
    if stop.call("wait", [interval]).truth() {
      break
    }
    ignore(record(state, text("during:").add(state.field("phase")), false))
  }
}

///|
fn observe(module_ : Obj, args : Obj, kwargs : Obj) -> Obj raise Failure {
  let runner = args.idx(0)
  let original = args.idx(1)
  let cuda = args.idx(2).attr("cuda")
  let threading = lib("threading")
  let stop = threading.call("Event", [])
  let prefix = path("dummy-profile")
  let log = open(prefix.add(text(".jsonl")), "x")
  defer (ignore(log.call("close", [])) catch { Upstream => () })
  let state = dict([
    ("cuda", cuda),
    ("release", args.idx(3)),
    ("phase", text("profile_enter")),
    ("path", prefix),
    ("events", num(0)),
    ("log", log),
    ("stop", stop),
    ("lock", threading.call("Lock", [])),
  ])
  let target = partial(module_.attr("watch"), [state])
  let thread = threading.call(
    "Thread",
    [],
    kw=dict([("target", target), ("daemon", flag(true))]),
  )
  history(cuda, true)
  defer (ignore(history(cuda, false)) catch { Upstream => () })
  let handles : Array[Obj] = []
  defer {
    ignore(stop.call("set", [])) catch {
      Upstream => ()
    }
    if (thread.call("is_alive", []).truth() catch { Upstream => false }) {
      ignore(thread.call("join", [])) catch {
        Upstream => ()
      }
    }
    for handle in handles {
      ignore(handle.call("remove", [])) catch {
        Upstream => ()
      }
    }
  }
  boundary(state, text("profile_enter"), false)
  let entries = runner.attr("model").call("named_modules", [])
  for entry in all(entries) {
    let name = entry.idx(0)
    if !name.call("__contains__", [text(".layers.")]).truth() {
      continue
    }
    let tail = name.call("split", [text(".")]).idx(-1)
    if tail.call("isdigit", []).truth() ||
      tail.call("__eq__", [text("mlp")]).truth() ||
      tail.call("__eq__", [text("self_attn")]).truth() ||
      tail.call("__eq__", [text("linear_attn")]).truth() {
      let layer = entry.idx(1)
      handles.push(
        layer.call("register_forward_pre_hook", [
          partial(module_.attr("before"), [state, name]),
        ]),
      )
      handles.push(
        layer.call("register_forward_hook", [
          partial(module_.attr("after"), [state, name]),
        ]),
      )
    }
  }
  ignore(thread.call("start", []))
  let call_args = [runner]
  for i in 4..<builtin("len", [args]).integer().to_int() {
    call_args.push(args.idx(i))
  }
  let result = original.invoke(call_args, kw=kwargs)
  boundary(state, text("profile_complete"), false)
  snapshot(cuda, prefix.add(text("-complete.pickle")))
  result
}
