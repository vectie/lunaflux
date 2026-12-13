///|
// Only validated context-local FP32 descriptors enter this startup pass.
// A strided matrix uses a conservative inclusive bounding interval.
fn paired_scratch_gemv(op : Instruction) -> Instruction {
  let w = op.words
  if w[0] != 5U || w[10] != 0U || w[4] < 2U || w[5] < 4U {
    return op
  }
  let dst = w[1].to_uint64()
  let end = dst + w[4].to_uint64()
  let a = w[2].to_uint64()
  let b = w[3].to_uint64()
  let last = b +
    (w[4] - 1U).to_uint64() * w[7].to_uint64() +
    (w[5] - 1U).to_uint64() * w[6].to_uint64()
  if !(end <= a || a + w[5].to_uint64() <= dst) || !(end <= b || last < dst) {
    return op
  }
  let words = w[:].to_owned()
  words[10] = 4U
  { words: ReadOnlyArray::from_array(words), }
}
