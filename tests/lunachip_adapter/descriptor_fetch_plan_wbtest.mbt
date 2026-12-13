///|
test "descriptor fetch costs include actual HALTs across concatenation and chunk boundaries" {
  let operation = @device.Instruction::copy(2048, 0, 4)
  let first = @device.PreparedProgram::new([operation])
  let plan = first.descriptor_fetch_plan()
  assert_eq(plan.non_halt_descriptors, 1L)
  assert_eq(plan.halt_descriptors, 1L)
  assert_eq(plan.scalar_fetch_edges, 96L)
  assert_eq(plan.four_word_fetch_edges, 26L)
  let joined = @device.PreparedProgram::concatenate([first, first])
  assert_eq(joined.descriptor_fetch_plan().non_halt_descriptors, 2L)
  assert_eq(joined.descriptor_fetch_plan().halt_descriptors, 1L)
  assert_eq(joined.descriptor_fetch_plan().four_word_fetch_edges, 39L)
  let boundary = @device.PreparedProgram::new(Array::make(2047, operation))
  let split = @device.PreparedProgram::concatenate([boundary, first])
  assert_eq(split.chunk_count(), 2)
  assert_eq(split.descriptor_fetch_plan().non_halt_descriptors, 2048L)
  assert_eq(split.descriptor_fetch_plan().halt_descriptors, 2L)
  assert_eq(split.descriptor_fetch_plan().scalar_fetch_edges, 2050L * 48L)
  assert_eq(split.descriptor_fetch_plan().four_word_fetch_edges, 2050L * 13L)
  let direct = @device.PreparedProgram::new(Array::make(2048, operation))
  assert_true(direct.descriptor_fetch_plan() == split.descriptor_fetch_plan())
  for i in 0..<2 {
    assert_eq(direct.chunk(i), split.chunk(i))
  }
}
