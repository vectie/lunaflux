///|
test "metadata prefetch mode is explicit and rejects ambiguous configuration" {
  assert_eq(metadata_prefetch_mode(None), None)
  assert_eq(metadata_prefetch_mode(Some("0")), Some(0U))
  assert_eq(metadata_prefetch_mode(Some("1")), Some(1U))
  for value in ["", "true", "2", " 1"] {
    let rejected = try {
      let _ = metadata_prefetch_mode(Some(value))
      false
    } catch {
      _ => true
    }
    assert_true(rejected)
  }
}
