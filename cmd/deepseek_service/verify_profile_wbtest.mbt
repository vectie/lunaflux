///|
test "Markov tiles preserve all bytes and ignore staging tail" {
  let len = 16384 * 3
  let original = FixedArray::makei(len + 43, i => {
    (i % 16 * 9 + i / 16 * 3 + i / 512 * 13 + i / 16384).to_byte()
  })
  let block = FixedArray::makei(original.length(), i => original[i])
  pack_markov_rows(block, len)
  for i in 0..<original.length() {
    let src = if i >= len {
      i
    } else {
      i / 16384 * 16384 + i / 16 % 32 * 512 + i / 512 % 32 * 16 + i % 16
    }
    assert_eq(block[i], original[src])
  }
  pack_markov_rows(block, len)
  for i in 0..<original.length() {
    assert_eq(block[i], original[i])
  }
  for n in [0, 16385, 65536] {
    assert_true((Some(pack_markov_rows(block, n)) catch { _ => None }) is None)
  }
}

///|
test "per-width target accounting keeps copy separate" {
  let p = Verification::new()
  p.observe(1, 1, false, 42UL)
  p.observe(6, 4, true, 64UL)
  p.observe(6, 6, false, 65UL)
  assert_eq(p.counts[0], 1)
  assert_eq(p.hits[0], 0)
  assert_eq(p.counts[5], 2)
  assert_eq(p.hits[5], 8)
  assert_eq(p.ms[5], 129UL)
  assert_eq(p.proposals, 10)
  assert_eq(p.copy_calls, 1)
  assert_eq(p.copy_proposals, 5)
  assert_eq(p.copy_hits, 3)
}
