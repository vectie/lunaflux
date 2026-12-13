///|
fn shared_load_fixture(
  op : UInt32,
  dst : UInt32,
  address : UInt32,
  n~ : UInt32 = 32U,
  flags~ : UInt32 = 0U,
) -> Instruction {
  {
    words: ReadOnlyArray::from_array([
      op, dst, 0U, 0U, n, 0U, 1U, 0U, address, 0U, flags, 0U, 0U, 0U, 0U, 0U,
    ]),
  }
}

///|
test "SLD1 preserves context instruction order and rejects cross-STORE version hazards" {
  let a = shared_load_fixture(14U, 128U, 0x1000U)
  let b = shared_load_fixture(14U, 256U, 0x2000U)
  let store = shared_load_fixture(15U, 0U, 0x3000U)
  let left = [store, a, Instruction::copy(512, 128, 32), b]
  let right = [a, Instruction::copy(768, 128, 32), b]
  let result = []
  append_context_prefix(result, left[:], right[:], shared_load=true)
  assert_eq(result.filter(op => op.words[0] == 14U).length(), 2)
  for ctx in [0U, 1U] {
    let projected = []
    for op in result {
      if op.words[0] == 14U && op.words[10] == 3U {
        let w = op.words[:].to_owned()
        w[10] = 0U
        w[15] = 0U
        projected.push(Instruction::{ words: ReadOnlyArray::from_array(w), })
      } else if op.words[15] == ctx {
        projected.push(context_instruction(op, 0U))
      }
    }
    let original = if ctx == 0U { left } else { right }
    assert_eq(projected.map(op => op.words), original.map(op => op.words))
  }
  // Right STORE changes a left LOAD, including partial interval overlap.
  for address in [0x1000U, 0x1040U] {
    let result = []
    let right = [shared_load_fixture(15U, 0U, address), a, b]
    append_context_prefix(result, left[:], right[:], shared_load=true)
    assert_true(result.iter().all(op => op.words[10] != 3U))
    assert_eq(
      result.map(op => op.words),
      (left + right.map(op => context_instruction(op, 1U))).map(op => op.words),
    )
  }
  // No general pointer alias proof or embedding equality assumption.
  for
    op in [
      shared_load_fixture(14U, 128U, 0x1000U, flags=1U),
      shared_load_fixture(14U, 0U, 0x1000U),
    ] {
    let result = []
    append_context_prefix(result, [op], [op], shared_load=true)
    assert_eq(result.length(), 2)
    assert_true(result.iter().all(op => op.words[10] != 3U))
  }
  // Different lengths, destinations and addresses cannot be coalesced.
  for
    other in [
      shared_load_fixture(14U, 128U, 0x1000U, n=64U),
      shared_load_fixture(14U, 256U, 0x1000U),
      shared_load_fixture(14U, 128U, 0x1080U),
    ] {
    let result = []
    append_context_prefix(result, [a], [other], shared_load=true)
    assert_eq(result.length(), 2)
  }
}

///|
test "SLD1 prepared pair is explicit and default descriptor bytes stay unchanged" {
  let matrix = Instruction::{
    words: ReadOnlyArray::from_array([
      4U, 2048U, 1024U, 0U, 512U, 1024U, 1U, 0U, 0U, 0U, 8U, 0U, 0U, 0U, 0U, 0U,
    ]),
  }
  let load = shared_load_fixture(14U, 1024U, 0x1000U)
  let p = PreparedProgram::new([load, matrix])
  let plain = PreparedProgram::pair_contexts(p, p)
  let explicit = PreparedProgram::pair_contexts(p, p, shared_load=false)
  assert_eq(plain.chunk(0), explicit.chunk(0))
  let shared = PreparedProgram::pair_contexts(p, p, shared_load=true)
  assert_eq(plain.chunk(0).unwrap().length(), 256)
  assert_eq(shared.chunk(0).unwrap().length(), 192)
  let data = shared.chunk(0).unwrap()
  assert_eq(data[0], b'\x0e')
  assert_eq(data[40], b'\x03')
  assert_eq(data[60], b'\x00')
}
