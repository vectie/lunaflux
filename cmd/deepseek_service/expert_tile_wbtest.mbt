///|
test "decode job fusion stops at the last short verifier width" {
  for rows in 1..<=6 {
    assert_eq(expert_group_symbol(rows, 32), "select6_jobs")
  }
  assert_eq(expert_group_symbol(7, 32), "group_experts_prefill")
  assert_eq(expert_group_symbol(512, 64), "group_experts_prefill64")
}
