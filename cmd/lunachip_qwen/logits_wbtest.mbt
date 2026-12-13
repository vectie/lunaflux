///|
test "WB11 snapshot decodes contiguous little-endian registers by word" {
  let v = b"\x01\x02\x03\x04\xff\xff\xff\xff\x00\x00\x00\x80\x05\x06\x07\x08"
  assert_eq(decode_wb_snapshot(v), [
    0x04030201U, 0xffffffffU, 0x80000000U, 0x08070605U,
  ])
  let rejected = try {
    ignore(decode_wb_snapshot(b"\x01\x02\x03\x04"))
    false
  } catch {
    _ => true
  }
  assert_true(rejected)
}
