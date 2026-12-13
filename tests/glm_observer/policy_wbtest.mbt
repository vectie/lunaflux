///|
test "memory guards preserve both independent KiB thresholds" {
  assert_true(retire_warmup(19398655))
  assert_false(retire_warmup(19398656))
  assert_true(retire_dummy(19922943))
  assert_false(retire_dummy(19922944))
}

///|
test "safetensors header must fit without crossing the file limit" {
  assert_false(valid_header(7, 1))
  assert_false(valid_header(8, 0))
  assert_true(valid_header(16, 8))
  assert_false(valid_header(16, 9))
  assert_false(valid_header(100000009, 100000001))
}

///|
test "independent mappings include the intra-page prefix once" {
  assert_eq(mapping(4096, 32, 4096), (4096L, 32L, 0L))
  assert_eq(mapping(4095, 32, 4096), (0L, 4127L, 4095L))
  assert_eq(mapping(65539, 16, 65536), (65536L, 19L, 3L))
}
