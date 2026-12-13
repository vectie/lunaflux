///|
test "Qwen3 mixed-width runs stop before the last whitespace scalar" {
  for
    (text, expected) in [
      (" \u{A0}x", 1),
      ("\u{3000} x", 3),
      (" \u{2000}\u{A0}x", 4),
      ("\u{3000}\n x", 4),
      (" \u{3000}", 4),
    ] {
    let data = @utf8.encode(text).to_fixedarray()
    assert_eq(
      qwen3_pretoken_end(data, data.length(), 0, include_marks=false),
      expected,
    )
  }
}
