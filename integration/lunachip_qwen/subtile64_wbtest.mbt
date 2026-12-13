///|
test "E144 eight-row slots invert exactly at all group sizes without duplicate reads" {
  for rows in [64, 128, 256, 512, 1024] {
    for columns in [1024, 2048, 3072] {
      let raw = Array::make(rows * columns * 2, b'\x00')
      for row in 0..<rows {
        for column in 0..<columns {
          let code = ((row * 769) ^ (column * 37)) & 16383
          let word = ((code & 8192) << 2) |
            ((80 + (code >> 7) % 64) << 7) |
            (code & 127)
          let at = (row * columns + column) * 2
          raw[at] = (word & 255).to_byte()
          raw[at + 1] = (word >> 8).to_byte()
        }
      }
      let packed = pack_context16_group(
        Bytes::from_array(raw[:])[:],
        rows,
        columns,
        contiguous=true,
        subtile=true,
      )
      let seen = Array::make(rows * columns, false)
      for slot in 0..<(packed.length() / 1024) {
        for item in 0..<512 {
          let bit = item * 14
          let at = slot * 1024 + bit / 8
          let code = (
              (
                packed[at].to_uint() |
                (packed[at + 1].to_uint() << 8) |
                (packed[at + 2].to_uint() << 16)
              ) >>
              (bit % 8)
            ) &
            16383U
          let word = (code & 127U) |
            (((code >> 8) + 80U) << 7) |
            ((code & 128U) << 8)
          let row = slot % (rows / 8) * 8 + item / 64
          let column = slot / (rows / 8) * 64 + item % 64
          let index = row * columns + column
          assert_false(seen[index])
          seen[index] = true
          assert_eq(
            word,
            raw[index * 2].to_uint() | (raw[index * 2 + 1].to_uint() << 8),
          )
        }
        assert_true(
          packed[slot * 1024 + 896:(slot + 1) * 1024]
          .iter()
          .all(x => x == b'\x00'),
        )
      }
      assert_true(seen.iter().all(x => x))
    }
  }
  let zero = Bytes::from_array(Array::make(64 * 1024 * 2, b'\x00')[:])
  try
    pack_context16_group(zero[:], 64, 1024, contiguous=true, subtile=true)
  catch {
    UnrepresentableE14(index=0, word=0U) => ()
    _ => fail("unexpected exponent error")
  } noraise {
    _ => fail("not lossless")
  }
  try pack_context16_group(zero[:], 64, 1024, subtile=true) catch {
    InvalidChunk => ()
    _ => fail("unexpected layout error")
  } noraise {
    _ => fail("layout dependency unchecked")
  }
}
