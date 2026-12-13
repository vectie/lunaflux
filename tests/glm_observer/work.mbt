// Read CPU metadata only. No CUDA tensor conversion or synchronization.
///|
fn work_values(
  source : Obj,
  rows : Obj,
  truncate : Bool,
  delta : Int64,
) -> Obj raise Failure {
  let seq = if truncate { source.get(builtin("slice", [rows])) } else { source }
  let list = builtin("list", [])
  for item in all(seq) {
    let n = builtin("int", [item]).integer()
    ignore(list.call("append", [num(n + delta)]))
  }
  list
}

///|
fn work_mark(
  torch : Obj,
  engine : String,
  rows : Obj,
  query : Obj,
  past : Obj,
) -> Unit raise Failure {
  let count = rows.integer()
  if builtin("len", [query]).integer() != count ||
    builtin("len", [past]).integer() != count {
    error("diagnostic work metadata length mismatch")
  }
  let row = dict([
    ("engine", text(engine)),
    ("rows", rows),
    ("query", query),
    ("past", past),
  ])
  let kw = dict([("separators", builtin("tuple", [text(",:")]))])
  let encoded = lib("json").call("dumps", [row], kw~)
  ignore(
    torch
    .attr("cuda")
    .attr("nvtx")
    .call("mark", [text("lf_work ").add(encoded)]),
  )
}

///|
fn vllm_work(
  torch : Obj,
  n : Obj,
  scheduled : Obj,
  past : Obj,
) -> Unit raise Failure {
  let rows = builtin("int", [n])
  work_mark(
    torch,
    "vllm",
    rows,
    work_values(scheduled, rows, false, 0),
    work_values(past, rows, true, 0),
  )
}

///|
fn sglang_work(torch : Obj, batch : Obj) -> Unit raise Failure {
  let rows = builtin("int", [batch.attr("batch_size")])
  if batch.attr("forward_mode").call("is_decode", []).truth() {
    let query = builtin("list", [])
    for _ in 0..<rows.integer().to_int() {
      ignore(query.call("append", [num(1)]))
    }
    work_mark(
      torch,
      "sglang",
      rows,
      query,
      work_values(batch.attr("seq_lens_cpu"), rows, true, -1),
    )
  } else if batch.attr("extend_seq_lens_cpu").0 != none_ptr() {
    work_mark(
      torch,
      "sglang",
      rows,
      work_values(batch.attr("extend_seq_lens_cpu"), rows, false, 0),
      work_values(batch.attr("extend_prefix_lens_cpu"), rows, false, 0),
    )
  } else {
    error("diagnostic work metadata absent")
  }
}
