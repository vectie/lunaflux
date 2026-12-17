///|
test "retained sparse history accounts frame and cache storage independently" {
  let attention = @precision_ir.IndexedSparseAttentionPrecision::new(
    index_head_count=1,
    index_head_dimension=4,
    query_head_count=2,
    key_value_head_count=1,
    query_key_dimension=4,
    value_dimension=4,
    pool_size=4,
    top_k=8,
    append_incomplete_tail=true,
    maximum_queries=8,
    maximum_history=32,
    maximum_workspace_bytes=100000L,
  )
  let plan = @precision_ir.IndexedSparseHistoryPrecision::new(
    attention,
    maximum_state_bytes=1216L,
  )
  assert_eq(plan.attention().capacity(), (8, 32))
  assert_eq(plan.buffer_bytes(), [256L, 256L, 256L, 256L, 128L, 20L, 12L, 32L])
  assert_eq(plan.state_bytes(), 1216L)
  try
    @precision_ir.IndexedSparseHistoryPrecision::new(
      attention,
      maximum_state_bytes=1215L,
    )
  catch {
    MemoryBudgetExceeded => ()
    e => raise e
  } noraise {
    _ => fail("request state ceiling ignored")
  }
}

///|
test "serial index ring fits a maximal append at any partial pool offset" {
  let d = @history.PagedHistoryDomain::new(
    rows_per_page=16,
    physical_pages=8,
    maximum_context=128,
    maximum_sequences=4,
  ).unwrap()
  for domain in [d, d.with_serial_pool_tail()] {
    let a = @precision_ir.IndexedSparseAttentionPrecision::new(
      index_head_count=1,
      index_head_dimension=4,
      query_head_count=2,
      key_value_head_count=1,
      query_key_dimension=4,
      value_dimension=4,
      pool_size=4,
      top_k=8,
      append_incomplete_tail=true,
      maximum_queries=32,
      maximum_history=128,
      maximum_workspace_bytes=1000000L,
      paged_history=domain,
    )
    let n = a.raw_index_rows()
    assert_eq(n, if domain.serial_pool_tail() { 36 } else { 128 })
    assert_eq(a.physical_history(), 128)
    for start in 0..<97 {
      let slots = Array::make(n, -1)
      for p in (start - start % 4)..<(start + 32) {
        slots[p % n] = p
      }
      for p in (start - start % 4)..<(start + 32) {
        assert_eq(slots[p % n], p)
      }
    }
  }
}
