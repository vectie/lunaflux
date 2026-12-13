///|
fn adaptive_inverse(
  packed : AdaptivePackedGroup,
  rows : Int32,
  columns : Int32,
) -> Bytes raise {
  let result = Array::make(rows * columns * 2, b'\x00')
  for segment in 0..<(columns / 64) {
    for block in 0..<(rows / 16) {
      let slot = segment * (rows / 16) + block
      let (width, base) = adaptive_format(packed.metadata()[slot])
      for i in 0..<1024 {
        let bit = i * width
        let at = slot * 2048 + bit / 8
        // Independent random-access inverse, not the packer's shift state.
        let raw = packed.payload()[at].to_uint() |
          (packed.payload()[at + 1].to_uint() << 8) |
          (packed.payload()[at + 2].to_uint() << 16)
        let code = (raw >> (bit % 8)) & ((1U << width) - 1U)
        let word = (code & 127U) |
          ((code & 128U) << 8) |
          ((base + (code >> 8)) << 7)
        let dst = ((block * 16 + i / 64) * columns + segment * 64 + i % 64) * 2
        result[dst] = word.to_byte()
        result[dst + 1] = (word >> 8).to_byte()
      }
      for i in (128 * width)..<2048 {
        assert_eq(packed.payload()[slot * 2048 + i], b'\x00')
      }
    }
  }
  Bytes::from_array(result[:])
}

///|
test "adaptive weight metadata rejects every unused encoding" {
  let mut accepted = 0
  for i in 0..<256 {
    let valid = i <= 48 || (i >= 64 && i <= 96) || i == 128
    try {
      let (width, base) = adaptive_format(i.to_byte())
      assert_true(valid)
      assert_true(width >= 12 && width <= 14)
      assert_true(base >= 80U && base + (1U << (width - 8)) - 1U <= 143U)
      accepted += 1
    } catch {
      InvalidChunk => assert_false(valid)
      _ => fail("unexpected error")
    }
  }
  assert_eq(accepted, 83)
}

///|
test "adaptive weight slot widths exact fields layouts and padding" {
  for columns in [1024, 2048, 3072] {
    let rows = 64
    let input = Array::make(rows * columns * 2, b'\x00')
    for row in 0..<rows {
      for column in 0..<columns {
        let tile = column / 64 * 4 + row / 16
        let i = row % 16 * 64 + column % 64
        let span = match tile % 3 {
          0 => 16
          1 => 32
          _ => 64
        }
        let exponent = 80 + i % span
        let word = ((i & 128) << 8) | (exponent << 7) | (i & 127)
        let at = (row * columns + column) * 2
        input[at] = word.to_byte()
        input[at + 1] = (word >> 8).to_byte()
      }
    }
    let source = Bytes::from_array(input[:])
    let packed = pack_adaptive_group(source[:], rows, columns)
    assert_eq(adaptive_inverse(packed, rows, columns), source)
    assert_eq(packed.metadata().length(), rows * columns / 1024)
    let mut bytes = 0UL
    for tag in packed.metadata() {
      let (width, _) = adaptive_format(tag)
      bytes += (width * 128).to_uint64()
    }
    assert_eq(packed.physical_bytes(), bytes)
  }
}

///|
test "adaptive weight pack rejects unsupported exponent without fallback" {
  for word in [0U, 0x8000U, 0x7f80U, 0x7fc1U, 0x27ffU, 0x4800U] {
    let data = Array::make(64 * 1024 * 2, b'\x00')
    data[0] = word.to_byte()
    data[1] = (word >> 8).to_byte()
    try {
      ignore(pack_adaptive_group(Bytes::from_array(data[:])[:], 64, 1024))
      fail("accepted unrepresentable weight")
    } catch {
      UnrepresentableE14(index~, word=actual) => {
        assert_eq(index, 0)
        assert_eq(actual, word)
      }
      _ => fail("wrong error")
    }
  }
}

///|
test "adaptive weights preserve every admitted sign exponent and mantissa" {
  let source = Array::make(64 * 1024 * 2, b'\x00')
  for i in 0..<(64 * 1024) {
    let code = i % 16384
    let word = (code & 127) | ((code & 128) << 8) | ((80 + (code >> 8)) << 7)
    source[i * 2] = word.to_byte()
    source[i * 2 + 1] = (word >> 8).to_byte()
  }
  let input = Bytes::from_array(source[:])
  assert_eq(
    adaptive_inverse(pack_adaptive_group(input[:], 64, 1024), 64, 1024),
    input,
  )
  for exponent in [80, 112, 128, 143] {
    for i in 0..<(64 * 1024) {
      let word = (i & 127) | ((i & 128) << 8) | (exponent << 7)
      source[i * 2] = word.to_byte()
      source[i * 2 + 1] = (word >> 8).to_byte()
    }
    let input = Bytes::from_array(source[:])
    assert_eq(
      adaptive_inverse(pack_adaptive_group(input[:], 64, 1024), 64, 1024),
      input,
    )
  }
}
