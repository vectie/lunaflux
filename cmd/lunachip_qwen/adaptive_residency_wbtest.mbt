///|
test "adaptive map reserves exactly the existing residency digest bytes" {
  let offset = 0xf0000
  let data = Array::make(1048576, b'\xff')
  fn accepted() -> Bool {
    adaptive_resident_map_available(Bytes::from_array(data[:])[:])
  }
  assert_true(accepted())
  for index in offset..<(offset + 64) {
    for tag in [b'\x00', b'\x40', b'\x80'] {
      data[index] = tag
      assert_false(accepted())
    }
    data[index] = b'\xff'
  }
  data[offset - 1] = b'\x00'
  data[offset + 64] = b'\x80'
  assert_true(accepted())
  assert_false(adaptive_resident_map_available(b""))
}
