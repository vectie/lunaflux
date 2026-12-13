///|
test "paired E13 exact inverse unique coverage canonical padding and explicit E14 choice" {
  for rows in [64, 128, 256, 512, 1024] {
    for columns in [1024, 2048, 3072] {
      let raw = Array::make(rows * columns * 2, b'\x00')
      for row in 0..<rows {
        for column in 0..<columns {
          let c = ((row * 769) ^ (column * 37)) & 8191
          let w = (c & 127) | (((c >> 8) + 96) << 7) | ((c & 128) << 8)
          let at = (row * columns + column) * 2
          raw[at] = (w & 255).to_byte()
          raw[at + 1] = (w >> 8).to_byte()
        }
      }
      let bytes = Bytes::from_array(raw[:])
      assert_eq(admit_paired_group(bytes[:], rows, columns), E13)
      let packed = pack_paired_group(bytes[:], rows, columns, E13)
      let seen = Array::make(rows * columns, false)
      for slot in 0..<(packed.length() / 2048) {
        for item in 0..<1024 {
          let bit = item * 13
          let at = slot * 2048 + bit / 8
          let c = (
              (
                packed[at].to_uint() |
                (packed[at + 1].to_uint() << 8) |
                (packed[at + 2].to_uint() << 16)
              ) >>
              (bit % 8)
            ) &
            8191U
          let w = (c & 127U) | (((c >> 8) + 96U) << 7) | ((c & 128U) << 8)
          let row = slot % (rows / 16) * 16 + item / 64
          let column = slot / (rows / 16) * 64 + item % 64
          let index = row * columns + column
          assert_false(seen[index])
          seen[index] = true
          assert_eq(
            w,
            raw[index * 2].to_uint() | (raw[index * 2 + 1].to_uint() << 8),
          )
        }
        assert_true(
          packed[slot * 2048 + 1664:(slot + 1) * 2048]
          .iter()
          .all(x => x == b'\x00'),
        )
      }
      assert_true(seen.iter().all(x => x))
      // One exponent outside E13 changes the explicit group choice, never bits.
      raw[0] = b'\x35'
      raw[1] = b'\x2d'
      let exceptional = Bytes::from_array(raw[:])
      assert_eq(admit_paired_group(exceptional[:], rows, columns), E14)
      assert_eq(
        pack_paired_group(exceptional[:], rows, columns, E14),
        pack_subtile64_group(exceptional[:], rows, columns),
      )
      try pack_paired_group(exceptional[:], rows, columns, E13) catch {
        UnrepresentableE14(index=0, word=0x2d35U) => ()
        _ => fail("wrong rejection")
      } noraise {
        _ => fail("silent precision or encoding fallback")
      }
    }
  }
  for w in [0U, 0x8000U, 0x7f80U, 0x7fc1U, 0xffffU, 0x2780U] {
    let raw = Array::make(64 * 1024 * 2, b'\x00')
    raw[0] = (w & 255U).to_byte()
    raw[1] = (w >> 8).to_byte()
    try admit_paired_group(Bytes::from_array(raw[:])[:], 64, 1024) catch {
      UnrepresentableE14(index=0, word~) => assert_eq(word, w)
      _ => fail("wrong unrepresentable error")
    } noraise {
      _ => fail("unadmitted BF16")
    }
  }
}

///|
test "paired plan rejects overlaps missing spans and incompatible geometry" {
  let a = PairedWeightGroup::new(0UL, 64, 1024, E13)
  let b = PairedWeightGroup::new(131072UL, 128, 1024, E14)
  let plan = PairedWeightPlan::new([b, a])
  assert_eq(plan.encoding(0UL, 64, 1024), E13)
  assert_eq(plan.encoding(131072UL, 128, 1024), E14)
  for groups in [[], [a, a], [a, PairedWeightGroup::new(2048UL, 64, 1024, E14)]] {
    try PairedWeightPlan::new(groups[:]) catch {
      InvalidChunk => ()
      _ => fail("wrong plan rejection")
    } noraise {
      _ => fail("bad plan accepted")
    }
  }
  for
    (address, rows, columns) in [
      (1024UL, 64, 1024),
      (0UL, 128, 1024),
      (131072UL, 128, 2048),
    ] {
    try plan.encoding(address, rows, columns) catch {
      InvalidChunk => ()
      _ => fail("wrong lookup rejection")
    } noraise {
      _ => fail("unchecked plan lookup")
    }
  }
}
