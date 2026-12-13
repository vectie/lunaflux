///|
test "store pass planning includes aligned middle bursts and retains scalar tails" {
  let device = @device.parse_contract(contract_text())
  for
    (address, count, bursts, scalar) in [
      (0x40000000UL, 128, 2L, 0L),
      (0x40000004UL, 128, 1L, 64L),
      (0x400000fcUL, 129, 2L, 1L),
      (0x40000000UL, 63, 0L, 63L),
      (0x40000000UL, 4096, 64L, 0L),
      (0x400000f8UL, 65, 0L, 65L),
    ] {
    let p = @device.PreparedProgram::new([
      @device.Instruction::store(device, 0, address, count),
    ])
    let plan = p.store_pass_plan()
    assert_eq(plan.burst_count, bursts)
    assert_eq(plan.scalar_words, scalar)
    assert_eq(plan.fill_words, bursts * 64L)
    assert_eq(plan.replay_words, bursts * 64L)
    let joined = @device.PreparedProgram::concatenate([p, p])
    assert_eq(joined.store_pass_plan().replay_words, bursts * 128L)
    assert_eq(joined.chunk(0).unwrap().length(), 3 * 64)
  }
}
