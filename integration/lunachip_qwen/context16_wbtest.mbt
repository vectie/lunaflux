///|
test "E142 preserves every BF16 word and reads each paired slot once" {
  for
    (rows, columns, contiguous) in [
      (64, 1024, false),
      (128, 2048, false),
      (1024, 3072, false),
      (64, 1024, true),
      (128, 2048, true),
      (1024, 3072, true),
    ] {
    let raw = Array::make(rows * columns * 2, b'\x00')
    for r in 0..<rows {
      for c in 0..<columns {
        let pattern = ((r * 769) ^ (c * 37)) & 16383
        let word = ((pattern & 8192) << 2) |
          ((80 + (pattern >> 7) % 64) << 7) |
          (pattern & 127)
        let i = (r * columns + c) * 2
        raw[i] = (word & 255).to_byte()
        raw[i + 1] = (word >> 8).to_byte()
      }
    }
    let packed = pack_context16_group(
      Bytes::from_array(raw[:])[:],
      rows,
      columns,
      contiguous~,
    )
    let seen = Array::make(rows * columns / 512, false)
    let mut payload = 0
    // Independently model the hardware's strided read requests and two rows
    // per decoded slot, including the upper K half and all sixteen contexts.
    for stripe in 0..<(columns / 256) {
      for pair in 0..<(rows / 2) {
        let upper = stripe >= columns / 512
        let physical_row = pair + (if upper { rows / 2 } else { 0 })
        let slot = if contiguous {
          stripe * rows / 2 + pair
        } else {
          physical_row * columns / 512 + stripe % (columns / 512)
        }
        assert_false(seen[slot])
        seen[slot] = true
        payload += 896
        for i in 0..<512 {
          let mut code = 0U
          for bit in 0..<14 {
            let at = i * 14 + bit
            code = code |
              (
                ((packed[slot * 1024 + at / 8].to_uint() >> (at % 8)) & 1U) <<
                bit
              )
          }
          let word = (code & 127U) |
            (((code >> 8) + 80U) << 7) |
            ((code & 128U) << 8)
          let row = pair * 2 + i / 256
          let column = stripe * 256 + i % 256
          let original = (row * columns + column) * 2
          assert_eq((word & 255U).to_byte(), raw[original])
          assert_eq((word >> 8).to_byte(), raw[original + 1])
        }
        assert_true(
          packed[slot * 1024 + 896:(slot + 1) * 1024]
          .iter()
          .all(x => x == b'\x00'),
        )
      }
    }
    assert_true(seen.iter().all(x => x))
    assert_eq(payload, rows * columns * 2 / 8 * 7)
  }
  for
    (rows, group) in [
      (64, 64),
      (384, 128),
      (1024, 1024),
      (1536, 512),
      (3072, 1024),
      (4096, 1024),
    ] {
    assert_eq(context16_group_rows(rows), group)
  }
}

///|
test "E142 rejects incompatible geometry and out of window exponents" {
  for rows in [0, 16, 63, 4097] {
    try context16_group_rows(rows) catch {
      InvalidChunk => ()
      _ => fail("unexpected group error")
    } noraise {
      _ => fail("invalid group admitted")
    }
  }
  let zero = Bytes::from_array(Array::make(64 * 1024 * 2, b'\x00')[:])
  try pack_context16_group(zero[:], 64, 1024) catch {
    UnrepresentableE14(index=0, word=0U) => ()
    _ => fail("unexpected E142 error")
  } noraise {
    _ => fail("zero was silently quantized")
  }
  try pack_context16_group(zero[:], 64, 512) catch {
    InvalidChunk => ()
    _ => fail("unexpected K error")
  } noraise {
    _ => fail("invalid K admitted")
  }
}
