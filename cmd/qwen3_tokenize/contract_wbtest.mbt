///|
test "preserve empty strings, whitespace and scalar order" {
  let rows = ["", " e\u{301} ", "𝟙二\n"]
  assert_eq(
    read_texts({ "format": "lunaflux.qwen3-text.v1", "texts": Json(rows) }),
    rows,
  )
}

///|
test "reject foreign profiles, nontext input and oversized batches" {
  let bad : Array[Json] = [
    { "format": "other", "texts": [] },
    { "format": "lunaflux.qwen3-text.v1", "texts": [42] },
    { "format": "lunaflux.qwen3-text.v1", "texts": Json(Array::make(129, "x")) },
  ]
  for request in bad {
    assert_true((Some(read_texts(request)) catch { _ => None }) is None)
  }
}
