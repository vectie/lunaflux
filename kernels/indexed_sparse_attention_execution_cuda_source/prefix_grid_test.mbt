///|
test "paged dense-prefix scoring stripes whole queries exactly once" {
  let plan = @precision.IndexedSparseAttentionPrecision::new(
    index_head_count=32,
    index_head_dimension=128,
    query_head_count=32,
    key_value_head_count=1,
    query_key_dimension=512,
    value_dimension=512,
    pool_size=4,
    top_k=2048,
    append_incomplete_tail=true,
    maximum_queries=32,
    maximum_history=262144,
    maximum_workspace_bytes=1073741824L,
    index_scoring=PrefixDenseE4M3,
    paged_history=@history.PagedHistoryDomain::new(
      rows_per_page=16,
      physical_pages=16385,
      maximum_context=262144,
      maximum_sequences=3,
    ).unwrap(),
  )
  let source = @indexed_sparse_attention_execution_cuda_source.indexed_sparse_attention_source(
    plan,
    symbol_prefix="prefix",
  )
  assert_eq(source.symbol(3), "prefix_index_scores_v2")
  let (blocks, threads) = source.launch(3)
  assert_eq((blocks, threads), (2048, 128))
  for live in [1, 2, 3, 17, 31, 32] {
    let visits = Array::make(2048 * live, 0)
    for cta in 0..<blocks {
      let query = cta % live
      let stride = 1 + (blocks - 1 - query) / live
      for tile = cta / live; tile < 2048; tile = tile + stride {
        visits[tile * live + query] += 1
      }
    }
    assert_true(visits.iter().all(n => n == 1))
  }
}
