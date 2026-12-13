///|
test "matrix row write plan preserves E142 alignment and concatenation" {
  let device = @device.parse_contract(contract_text())
  let operations = [
    @device.Instruction::bf16_gemv(
      device,
      4096,
      0,
      0x40000000UL,
      1024,
      1024,
      lossless_e14=true,
      context16=true,
    ),
    @device.Instruction::bf16_gemv(
      device,
      4097,
      0,
      0x40000000UL,
      128,
      1024,
      lossless_e14=true,
      context16=true,
    ),
    @device.Instruction::bf16_gemv(device, 4096, 0, 0x40000000UL, 64, 1024),
    @device.Instruction::copy(2048, 0, 64),
  ]
  let program = @device.PreparedProgram::new(operations)
  let plan = program.matrix_row_write_plan()
  assert_eq(plan.scalar_write_cycles, 1152L)
  assert_eq(plan.row4_write_cycles, 384L)
  assert_eq(plan.row4_rows, 1024L)
  assert_eq(plan.row4_descriptors, 1L)
  let joined = @device.PreparedProgram::concatenate([program, program])
  assert_eq(joined.matrix_row_write_plan().row4_write_cycles, 768L)
  assert_eq(joined.matrix_row_write_plan().scalar_write_cycles, 2304L)
  assert_eq(program.chunk(0).unwrap().length(), 5 * 64)
  assert_eq(joined.chunk(0).unwrap().length(), 9 * 64)
}
