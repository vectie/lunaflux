///|
test "only dense-prefix query and head projections can be skipped" {
  for
    scoring in [
      @precision.IndexScoringLaw::RowScaledE4M3Matrix,
      PrefixDenseE4M3,
    ] {
    let base = @precision.IndexedSparseAttentionPrecision::new(
      index_head_count=32,
      index_head_dimension=128,
      query_head_count=32,
      key_value_head_count=32,
      query_key_dimension=256,
      value_dimension=256,
      pool_size=4,
      top_k=2048,
      append_incomplete_tail=true,
      maximum_queries=64,
      maximum_history=8192,
      paged_history=@history.PagedHistoryDomain::new(
        rows_per_page=16,
        physical_pages=513,
        maximum_context=8192,
        maximum_sequences=8,
      ).unwrap(),
      maximum_workspace_bytes=1073741824L,
      attention_accumulation=TiledFloat32,
      index_scoring=scoring,
    )

    let plan = @precision.IndexedSparseProjectionPrecision::new(
      base,
      hidden_width=4096,
      query_rank=1024,
      key_value_rank=512,
      rms_epsilon=1.0e-5,
      index_layer_norm_epsilon=1.0e-5,
      maximum_workspace_bytes=1073741824L,
      projection_law=MatrixFloat32,
      cache_law=LatentBFloat16,
    )
    let source = @indexed_sparse_projection_cuda_source.indexed_sparse_projection_source(
      plan,
      symbol_prefix="replay",
    )
    for i in 0..<12 {
      assert_eq(
        source.ranked_symbol(i) is Some(_),
        scoring is PrefixDenseE4M3 && i is (7 | 10),
      )
    }
  }
}
