///|
test "TV31 prefix projection, all three DDR hazards and nonidentical loads" {
  let load = shared_load_fixture(14U, 1024U, 0x1000U)
  let store = shared_load_fixture(15U, 0U, 0x1040U)
  let copy = Instruction::copy(512, 1024, 32)
  for (c, d) in [(0, 1), (1, 2), (0, 2)] {
    let p = [[copy], [copy], [copy]]
    p[c].push(load)
    p[d].push(store)
    for row in p {
      row.push(load)
    }
    let out = []
    triple_prefix(out, p.map(row => row[:]))
    let expected = []
    for i, row in p {
      for op in row {
        expected.push(context_instruction(op, i.reinterpret_as_uint()).words)
      }
    }
    assert_eq(out.map(op => op.words), expected)
  }
  let other = shared_load_fixture(14U, 1024U, 0x2000U)
  let programs = [[copy, load, other], [load, copy, other], [copy, load, copy]]
  let out = []
  triple_prefix(out, programs.map(row => row[:]))
  assert_eq(out.filter(op => op.words[10] == 4U).length(), 1)
  for c in 0..<3 {
    let projected = []
    for op in out {
      if op.words[10] == 4U {
        projected.push(load.words)
      } else if op.words[15] == c.reinterpret_as_uint() {
        projected.push(context_instruction(op, 0U).words)
      }
    }
    assert_eq(projected, programs[c].map(op => op.words))
  }
}

///|
test "TV31 one descriptor feeds three ordered writebacks and rejects incomplete or mixed plans" {
  let w = [
    4U, 2048U, 1024U, 0U, 512U, 1024U, 1U, 0U, 0U, 0U, 8U, 0U, 0U, 0U, 0U, 0U,
  ]
  let matrix = Instruction::{ words: ReadOnlyArray::from_array(w), }
  let load = shared_load_fixture(14U, 1024U, 0x1000U)
  let p = PreparedProgram::new([load, matrix])
  let combined = PreparedProgram::triple_contexts(p, p, p)
  assert_eq(combined.chunk_count(), 1)
  let bytes = combined.chunk(0).unwrap()
  assert_eq(bytes.length(), 3 * 64)
  assert_eq(bytes[40].to_uint(), 4U)
  assert_eq(bytes[104].to_uint(), 10U)
  assert_eq(combined.matrix_row_write_plan().scalar_write_cycles, 1536L)
  assert_eq(combined.matrix_row_write_plan().row4_write_cycles, 384L)
  let empty = PreparedProgram::new([load])
  let wrong = w.copy()
  wrong[8] = 2048U
  let mismatch = PreparedProgram::new([
    Instruction::{ words: ReadOnlyArray::from_array(wrong), },
  ])
  for bad in [empty, mismatch, combined, PreparedProgram::pair_contexts(p, p)] {
    try PreparedProgram::triple_contexts(p, p, bad) catch {
      InvalidProgram => ()
      _ => fail("unexpected TV31 error")
    } noraise {
      _ => fail("unsafe stream admitted")
    }
  }
}
