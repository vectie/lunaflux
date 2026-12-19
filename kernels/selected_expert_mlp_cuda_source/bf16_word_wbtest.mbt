///|
/// Exhaust both adjacent FP4 code pairs. The CUDA decoder uses the same
/// mask on each half, with padding between sign and magnitude.
test "three shift-ready FP4 pairs and the remaining split pair are reversible" {
  let helpers = bf16_mma_helpers()
  assert_true(helpers.contains("if constexpr(J<3)x=(v<<(3*J))&0x81c081c0u;"))
  assert_true(helpers.contains("lf_decode_pair<3>(bits)"))
  for v in 0..<65536 {
    let packed = ((v & 7) << 6) |
      ((v & 8) << 12) |
      ((v & 0x70) >> 1) |
      ((v & 0x80) << 5) |
      ((v & 0x700) >> 8) |
      ((v & 0x800) >> 2) |
      ((v & 0x3000) >> 2) |
      ((v & 0xc000) >> 1)
    for i in 0..<4 {
      let x = if i < 3 {
        (packed << (3 * i)) & 0x81c0
      } else {
        ((packed >> 4) & 0xc0) |
        ((packed >> 5) & 0x100) |
        ((packed << 1) & 0x8000)
      }
      let code = v >> (4 * i)
      assert_eq(x, ((code & 7) << 6) | ((code & 8) << 12))
    }
  }
}

///|
test "four-warp stripes cover each K32 record exactly once" {
  for (cols, k) in [(1024, 4096), (4096, 1024), (160, 256)] {
    let blocks = k / 32
    let size = cols / 32 * blocks
    let seen = FixedArray::make(size, false)
    for record in 0..<size {
      let tile = record / blocks
      let step = record % blocks
      let prepared = if cols % 128 == 0 {
        record / (k / 8) * (k / 8) + 4 * step + tile % 4
      } else {
        record
      }
      let fetched = if cols % 128 == 0 {
        tile / 4 * (k / 8) + step * 4 + tile % 4
      } else {
        tile * blocks + step
      }
      assert_eq(prepared, fetched)
      assert_false(seen[fetched])
      seen[fetched] = true
    }
  }
}

///|
test "equal CTA waves do not split a stripe or omit the final expert" {
  for (tiles, grid) in [(32, 240), (128, 256)] {
    for experts in 1..<=24 {
      let stripes = experts * tiles / 4
      let waves = (stripes + grid - 1) / grid
      let pitch = (stripes + waves - 1) / waves
      let seen = FixedArray::make(stripes * 4, false)
      let mut count = 0
      for block in 0..<pitch {
        for warp in 0..<4 {
          for unit = block * 4 + warp
              unit < stripes * 4
              unit = unit + pitch * 4 {
            assert_eq(unit % 4, warp)
            assert_false(seen[unit])
            seen[unit] = true
            count += 1
          }
        }
      }
      assert_true(pitch <= grid)
      assert_eq(count, stripes * 4)
    }
  }
}
