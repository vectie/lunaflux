///|
fn tiered_test_bits(
  bytes : BytesView,
  start : Int32,
  bit : Int32,
  width : Int32,
) -> UInt32 {
  let mut value = 0U
  for i in 0..<width {
    value = value |
      (((bytes[start + (bit + i) / 8].to_uint() >> ((bit + i) % 8)) & 1U) << i)
  }
  value
}

///|
test "T11 exact mixed slots, side-plane boundaries and legacy rejection" {
  let rows = 64
  let columns = 1024
  let raw = Array::make(rows * columns * 2, b'\x00')
  for row in 0..<rows {
    for column in 0..<columns {
      let i = row % 16 * 64 + column % 64
      let e = match column / 64 % 4 {
        0 => [120, 121, 122, 119, 120, 121, 120, 115][i % 8]
        1 => 112 + i % 16
        2 => if i == 0 { 96 } else { 127 }
        _ => if i == 0 { 80 } else { 143 }
      }
      let w = ((i % 2) << 15) | (e << 7) | (i % 128)
      let at = (row * columns + column) * 2
      raw[at] = (w & 255).to_byte()
      raw[at + 1] = (w >> 8).to_byte()
    }
  }
  let source = Bytes::from_array(raw[:])
  let packed = pack_tiered_group(source[:], rows, columns)
  let tags = packed.metadata()
  assert_eq(tags[0].to_uint() >> 6, 3U)
  assert_eq(tags[4].to_uint() >> 6, 0U)
  assert_eq(tags[8].to_uint() >> 6, 1U)
  assert_eq(tags[12].to_uint() >> 6, 2U)
  assert_true((Some(adaptive_format(tags[0])) catch { _ => None }) is None)
  assert_true((Some(tiered_format(b'\xff')) catch { _ => None }) is None)
  assert_eq(
    packed.physical_bytes(),
    (11 + 12 + 13 + 14).to_uint64() * 128UL * 16UL,
  )
  for slot in 0..<64 {
    let (width, base) = tiered_format(tags[slot])
    let mut extra = 0
    for i in 0..<1024 {
      let bits = if width == 11 { 10 } else { width }
      let start = slot * 2048 + (if width == 11 { 128 } else { 0 })
      let code = tiered_test_bits(packed.payload(), start, i * bits, bits)
      let e = if width == 11 {
        match code >> 8 {
          0U => 120U
          1U => 121U
          2U => {
            let bit = tiered_test_bits(packed.payload(), slot * 2048, extra, 1)
            extra += 1
            if bit == 0U {
              122U
            } else {
              119U
            }
          }
          _ => {
            let residual = tiered_test_bits(
              packed.payload(),
              slot * 2048,
              extra,
              4,
            )
            extra += 4
            base + residual
          }
        }
      } else {
        base + (code >> 8)
      }
      let restored = (code & 127U) | ((code & 128U) << 8) | (e << 7)
      let at = ((slot % 4 * 16 + i / 64) * columns + slot / 4 * 64 + i % 64) * 2
      assert_eq(
        restored,
        source[at].to_uint() | (source[at + 1].to_uint() << 8),
      )
    }
    for i in (width * 128)..<2048 {
      assert_eq(packed.payload()[slot * 2048 + i], b'\x00')
    }
  }
}
