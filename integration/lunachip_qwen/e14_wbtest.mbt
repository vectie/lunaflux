///|
test "E141 startup encoder exactly round trips all representable BF16 patterns" {
  let source = Array::make(32768, b'\x00')
  for i in 0..<16384 {
    let sign = i / 8192
    let exponent = 80 + i / 128 % 64
    let word = ((sign << 15) | (exponent << 7) | (i % 128)).reinterpret_as_uint()
    source[2 * i] = (word & 255U).to_byte()
    source[2 * i + 1] = (word >> 8).to_byte()
  }
  let packed = pack_e14_slots(Bytes::from_array(source[:])[:])
  assert_eq(packed.length(), source.length())
  for i in 0..<16384 {
    // Independent bit-wise decoder crosses every byte alignment.
    let mut code = 0U
    for bit in 0..<14 {
      let offset = i % 512 * 14 + bit
      let byte = packed[i / 512 * 1024 + offset / 8].to_uint()
      code = code | (((byte >> (offset % 8)) & 1U) << bit)
    }
    let restored = (code & 127U) |
      (((code >> 8) + 80U) << 7) |
      ((code & 128U) << 8)
    assert_eq((restored & 255U).to_byte(), source[2 * i])
    assert_eq((restored >> 8).to_byte(), source[2 * i + 1])
  }
  for slot in 0..<32 {
    assert_true(
      packed[slot * 1024 + 896:(slot + 1) * 1024].iter().all(x => x == b'\x00'),
    )
  }
}

///|
test "E141 rejects unsupported weights and incomplete slots instead of quantizing" {
  for word in [0U, 0x8000U, 1U, 0x7f80U, 0xff80U, 0x7fc1U, 79U << 7, 144U << 7] {
    let bytes = Array::makei(1024, i => {
      if i % 2 == 0 {
        b'\x80'
      } else {
        b'\x3f'
      }
    })
    bytes[1022] = (word & 255U).to_byte()
    bytes[1023] = (word >> 8).to_byte()
    let rejected = try {
      ignore(pack_e14_slots(Bytes::from_array(bytes[:])[:]))
      false
    } catch {
      UnrepresentableE14(index~, word=actual) => index == 511 && actual == word
      _ => false
    }
    assert_true(rejected)
  }
  for size in [0, 2, 1023, 1025, 1049600] {
    let rejected = try {
      ignore(
        pack_e14_slots(Bytes::from_array(Array::make(size, b'\x00')[:])[:]),
      )
      false
    } catch {
      InvalidChunk => true
      _ => false
    }
    assert_true(rejected)
  }
}
