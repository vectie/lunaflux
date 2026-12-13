///|
test "descriptor prefetch bootstrap configuration is explicit" {
  assert_false(descriptor_prefetch_enabled(None))
  assert_false(descriptor_prefetch_enabled(Some("0")))
  assert_true(descriptor_prefetch_enabled(Some("1")))
  try descriptor_prefetch_enabled(Some("yes")) catch {
    _ => ()
  } noraise {
    _ => fail("unknown DPF1 configuration")
  }
}
