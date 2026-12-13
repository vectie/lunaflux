///|
test "cold upload accepts complete adaptive map and retains tensor coverage" {
  assert_eq(weight_upload_total(0), 1192099840L)
  assert_eq(weight_upload_total(1048576), 1193148416L)
  assert_eq(complete_weight_upload(1192099840L, 0), 1192099840L)
  // Exact transport total from the first full adaptive board upload. The old
  // fixed completion assertion rejected this after all tensors were written.
  assert_eq(complete_weight_upload(1193148416L, 1048576), 1193148416L)
  for
    (uploaded, metadata) in [
      (1192099840L, 1048576), // Missing the map must not be silently accepted.
      (1048576L, 1048576), // The map cannot substitute for tensor coverage.
      (1193148412L, 1048576),
      (1193148420L, 1048576),
      (1193148416L, 0),
      (1192099840L, 4),
    ] {
    try complete_weight_upload(uploaded, metadata) catch {
      _ => ()
    } noraise {
      _ => fail("incomplete or mismatched upload was accepted")
    }
  }
}
