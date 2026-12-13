// The independent upstream save/reload operations remain in safetensors.
///|
fn fixture(torch : Obj, iterator : Obj) -> Unit raise Failure {
  let safe = lib("safetensors.torch")
  let temp = lib("tempfile").call("TemporaryDirectory", [])
  defer (ignore(temp.call("cleanup", [])) catch { Upstream => () })
  let folder = temp.attr("name")
  let first = folder.add(text("/a.safetensors"))
  let second = folder.add(text("/b.safetensors"))
  let expected = dict([])
  for
    (key, dtype, size) in [
      ("bf16", "bfloat16", 128),
      ("float", "float32", 33),
      ("u8", "uint8", 23),
      ("i64", "int64", 3),
      ("fp8", "float8_e4m3fn", 16),
    ] {
    let tensor = torch.call("arange", [num(size.to_int64())])
    expected.put(key, tensor.call("to", [torch.attr(dtype)]))
  }
  let empty = torch.call("empty", [num(0), num(8)])
  expected.put("empty", empty)
  ignore(safe.call("save_file", [expected, first]))
  let later_ = torch.call("arange", [num(2048)]).call("float", [])
  ignore(safe.call("save_file", [dict([("later", later_)]), second]))
  expected.put("later", later_)
  let files = builtin("list", [])
  for file in [first, second] {
    ignore(files.call("append", [file]))
  }
  let actual = builtin("dict", [
    iterator.invoke([files, flag(false), flag(false)]),
  ])
  if !actual
    .call("keys", [])
    .call("__eq__", [expected.call("keys", [])])
    .truth() {
    error("owned reader changed tensor names")
  }
  for name in all(actual) {
    let tensor = actual.get(name)
    let original = expected.get(name)
    let bytes = torch.attr("uint8")
    if tensor.attr("dtype").0 != original.attr("dtype").0 ||
      !tensor.attr("shape").call("__eq__", [original.attr("shape")]).truth() ||
      !torch
      .call("equal", [
        tensor.call("view", [bytes]),
        original.call("view", [bytes]),
      ])
      .truth() {
      error("owned reader changed tensor dtype, shape or contents")
    }
  }
  ignore(
    check(
      set_ptr(actual.field("float").0, num(0).0, check(double_ptr(123.0)).0),
    ),
  )
  let initial = safe
    .call("load_file", [first])
    .field("float")
    .idx(0)
    .call("item", [])
  if initial.truth() {
    error("consumer mutation reached the checkpoint")
  }
  ignore(
    builtin("print", [
      text(
        "owned tensors survive iterator retirement; BF16/F32/U8/I64/E4M3 bytes exact; no GPU payload",
      ),
    ]),
  )
}
