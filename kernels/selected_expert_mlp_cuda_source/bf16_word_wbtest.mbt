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
