///|
test "paired contexts keep causal prefix order and read each matrix once" {
  // Construct within the owning package; public preparation still validates
  // addresses and numerical shapes before this assembly step.
  let words : Array[UInt32] = [
    4U, 2048U, 1024U, 0U, 512U, 1024U, 1U, 0U, 0U, 0U, 8U, 0U, 0U, 0U, 0U, 0U,
  ]
  let matrix = Instruction::{ words: ReadOnlyArray::from_array(words), }
  let a = PreparedProgram::new([
    Instruction::copy(0, 4096, 64),
    matrix,
    Instruction::copy(8000, 2048, 64),
  ])
  let b = PreparedProgram::new([
    Instruction::copy(0, 8192, 64),
    matrix,
    Instruction::copy(9000, 2048, 64),
  ])
  let pair = PreparedProgram::pair_contexts(a, b)
  let bytes = pair.chunk(0).unwrap()
  assert_eq(bytes.length(), 6 * 64)
  fn word(row : Int32, field : Int32) -> UInt32 {
    let at = row * 64 + field * 4
    bytes[at].to_uint() |
    (bytes[at + 1].to_uint() << 8) |
    (bytes[at + 2].to_uint() << 16) |
    (bytes[at + 3].to_uint() << 24)
  }
  assert_eq(
    [word(0, 0), word(1, 0), word(2, 0), word(3, 0), word(4, 0), word(5, 0)],
    [1U, 1U, 4U, 1U, 1U, 0U],
  )
  assert_eq([word(0, 15), word(1, 15), word(2, 15), word(3, 15), word(4, 15)], [
    0U, 1U, 0U, 0U, 1U,
  ])
  assert_eq(word(2, 10), 9U)
  assert_eq(pair.matrix_row_write_plan().scalar_write_cycles, 1024L)
  for field in [1, 2, 4, 5, 8, 10, 15] {
    let changed = words.copy()
    changed[field] += 1U
    let other = PreparedProgram::new([
      Instruction::{ words: ReadOnlyArray::from_array(changed), },
    ])
    try
      PreparedProgram::pair_contexts(PreparedProgram::new([matrix]), other)
    catch {
      InvalidProgram => ()
      _ => fail("wrong rejection")
    } noraise {
      _ => fail("mismatched or tail-bearing matrices paired")
    }
  }
  let wide = words.copy()
  wide[4] = 1024U
  let p = PreparedProgram::new([
    Instruction::{ words: ReadOnlyArray::from_array(wide), },
  ])
  try PreparedProgram::pair_contexts(p, p) catch {
    InvalidProgram => ()
    _ => fail("wrong rejection")
  } noraise {
    _ => fail("old row1024 layout admitted")
  }
}
