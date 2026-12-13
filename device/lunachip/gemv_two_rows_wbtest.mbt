///|
test "G2R1 admits independent FP32 rows and preserves alias-sensitive descriptors" {
  fn op(
    dst : UInt32,
    rows : UInt32,
    cols : UInt32,
    bs : UInt32,
    br : UInt32,
  ) -> Instruction {
    {
      words: ReadOnlyArray::from_array([
        5U, dst, 0U, 128U, rows, cols, bs, br, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 1U,
      ]),
    }
  }
  for
    x in [
      op(4096U, 2U, 4U, 1U, 4U),
      op(4096U, 3U, 17U, 3U, 1U),
      op(4096U, 5U, 65U, 1U, 65U),
    ] {
    let paired = paired_scratch_gemv(x)
    assert_eq(paired.words[10], 4U)
    for i in 0..<16 {
      if i != 10 {
        assert_eq(paired.words[i], x.words[i])
      }
    }
    assert_eq(paired_scratch_gemv(paired).words, paired.words)
  }
  for
    x in [
      op(0U, 2U, 4U, 1U, 4U),
      op(3U, 2U, 4U, 1U, 4U),
      op(128U, 3U, 17U, 3U, 1U),
      op(176U, 3U, 17U, 3U, 1U),
      op(4096U, 1U, 17U, 1U, 17U),
      op(4096U, 3U, 3U, 1U, 3U),
    ] {
    assert_eq(paired_scratch_gemv(x).words, x.words)
  }
  // Boundary at the inclusive matrix end is safe only after its final word.
  assert_eq(paired_scratch_gemv(op(179U, 3U, 17U, 3U, 1U)).words[10], 4U)
}

///|
test "G2R1 is an explicit paired-program option, preserving shared LOAD and contexts" {
  let matrix = Instruction::{
    words: ReadOnlyArray::from_array([
      4U, 2048U, 1024U, 0U, 512U, 1024U, 1U, 0U, 0U, 0U, 8U, 0U, 0U, 0U, 0U, 0U,
    ]),
  }
  let gemv = Instruction::{
    words: ReadOnlyArray::from_array([
      5U, 4096U, 0U, 128U, 3U, 17U, 1U, 17U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U,
    ]),
  }
  let load = shared_load_fixture(14U, 1024U, 0x1000U)
  let program = PreparedProgram::new([load, gemv, matrix])
  let old = PreparedProgram::pair_contexts(program, program, shared_load=true)
  let explicit = PreparedProgram::pair_contexts(
    program,
    program,
    shared_load=true,
    gemv_rows2=false,
  )
  assert_eq(old.chunk(0), explicit.chunk(0))
  let paired = PreparedProgram::pair_contexts(
    program,
    program,
    shared_load=true,
    gemv_rows2=true,
  )
  let a = old.chunk(0).unwrap()
  let b = paired.chunk(0).unwrap()
  assert_eq(a.length(), b.length())
  let mut changed = 0
  for i in 0..<a.length() {
    if a[i] != b[i] {
      assert_eq(i % 64, 40)
      assert_eq(a[i], b'\x00')
      assert_eq(b[i], b'\x04')
      changed += 1
    }
  }
  assert_eq(changed, 2)
}
