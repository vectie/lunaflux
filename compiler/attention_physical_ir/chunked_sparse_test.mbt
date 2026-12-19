///|
test "chunked sparse attention lowering derives exact partition merge scratch" {
  let lowering = @attention_physical_ir.SparseAttentionLowering::chunked_merge(
    chunk_size=16,
    partitions=16,
    value_dimension=512,
  ).unwrap()
  assert_true(lowering.reuse_numerator())
  assert_true(lowering.dense_retain())
  // 16 partitions * (512 + 2) floats * 4 bytes = 32896 bytes per workgroup.
  assert_eq(lowering.extra_workgroup_scratch_bytes(), 32896L)
  assert_eq(
    lowering.regime(),
    @attention_physical_ir.HistoryRegime::DenseShort(2048),
  )
}

///|
test "staged default lowering requires zero extra partition scratch" {
  let staged = @attention_physical_ir.SparseAttentionLowering::staged_default()
  assert_eq(staged.extra_workgroup_scratch_bytes(), 0L)
  assert_true(staged.reuse_numerator())
  assert_true(staged.dense_retain())
}
