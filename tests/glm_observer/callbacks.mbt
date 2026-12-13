///|
#export_name("lf_dispatch")
pub fn dispatch(
  op : Int32,
  module_ : UInt64,
  args : UInt64,
  kwargs : UInt64,
) -> UInt64 {
  run(op, Obj(module_), Obj(args), Obj(kwargs)).0 catch {
    Upstream => 0UL
  }
}

///|
fn run(
  op : Int32,
  module_ : Obj,
  args : Obj,
  kwargs : Obj,
) -> Obj raise Failure {
  let first = args.idx(0)
  match op {
    0 => history(first.attr("cuda"), args.idx(1).truth())
    1 => warmup(first, args.idx(1), args.idx(2), args.idx(3).truth())
    2 => release(first, args.idx(1))
    3 => return observe(module_, args, kwargs)
    4 => watch(first)
    5 => boundary(first, text("before:").add(args.idx(1)), false)
    6 => boundary(first, text("after:").add(args.idx(1)), true)
    7 => return loader(first, args.idx(1))
    8 => return track(first, args.idx(1), args.idx(2))
    9 => loader_resumed(first)
    10 => complete(first)
    11 => return reader(first, args.idx(1), args.idx(2))
    12 => return parts(first)
    13 => return tensor(first, args.idx(1), args.idx(2))
    14 => returned(first, args.idx(1))
    15 => vllm_work(first, args.idx(1), args.idx(2), args.idx(3))
    16 => sglang_work(first, args.idx(1))
    17 => fixture(first, args.idx(1))
    _ => error("unexpected observer operation")
  }
  none()
}
