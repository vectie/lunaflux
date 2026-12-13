///|
test "vector issue plan keeps exact aligned broadcast immediate and scalar tails" {
  let ops = [
    @device.Instruction::binary(Add, 128, 0, 64, 64),
    @device.Instruction::scalar(Multiply, 128, 0, Broadcast(67), 64),
    @device.Instruction::scalar(Add, 0, 0, Immediate(1.0), 64),
    @device.Instruction::copy(128, 1, 63),
    @device.Instruction::binary(Multiply, 128, 0, 64, 3),
    @device.Instruction::reduce(Sum, 128, 0, 64),
  ]
  let program = @device.PreparedProgram::new(ops)
  let plan = program.vector_issue_plan()
  assert_eq(plan.scalar_issue_cycles, 255L)
  assert_eq(plan.vector4_issue_cycles, 111L)
  assert_eq(plan.vector4_elements, 192L)
  assert_eq(plan.vector4_descriptors, 3L)
  let joined = @device.PreparedProgram::concatenate([program, program])
  assert_eq(joined.vector_issue_plan().scalar_issue_cycles, 510L)
  assert_eq(joined.vector_issue_plan().vector4_issue_cycles, 222L)
  assert_eq(joined.vector_issue_plan().vector4_elements, 384L)
  // Metadata does not insert instructions or change program boundaries.
  assert_eq(program.chunk_count(), 1)
  assert_eq(program.chunk(0).unwrap().length(), 7 * 64)
  assert_eq(joined.chunk_count(), 1)
  assert_eq(joined.chunk(0).unwrap().length(), 13 * 64)
}
