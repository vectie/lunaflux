///|
test "short paged staging preserves ordered multiply-add chains and fallback geometry" {
  let domain = @physical.PagedHistoryDomain::new(
    rows_per_page=16,
    physical_pages=128,
    maximum_context=2048,
    maximum_sequences=1,
  ).unwrap()
  for dimension in [256, 512] {
    let generated = @selected_sparse_attention_cuda_source.selected_sparse_source(
      query_heads=8,
      kv_heads=1,
      qk_dimension=512,
      value_dimension=dimension,
      selected_width=2051,
      maximum_queries=3,
      maximum_history=2048,
      symbol="short_history",
      paged_history=domain,
      score_dimension=256,
    )
    let text = @utf8.decode(generated.source_bytes())
    assert_eq(generated.launch(), (24, 256))
    assert_true(text.contains("rsqrtf(256.0f)"))
    assert_true(text.contains("if (!row_valid) return"))
    assert_true(text.contains("if (visible == 0) return"))
    assert_true(text.contains("component += blockDim.x"))
    if dimension == 512 {
      assert_true(
        text.contains("blockDim.x==256 && query_count<=3 && visible<=512"),
      )
      assert_true(
        text.contains("__fadd_rn(__fadd_rn(dot,product.x),product.y)"),
      )
      assert_true(text.contains("__fadd2_rn(s0,__fmul2_rn"))
      assert_true(text.contains("scores=staged_scores"))
      assert_false(text.contains("#if defined(LF_STAGE_SPARSE)"))
      assert_false(text.contains("#ifdef LF_REUSE_NUMERATOR"))
      assert_false(text.contains("#ifdef LF_DENSE_RETAIN"))
    } else {
      assert_false(text.contains("LF_STAGE_SPARSE"))
    }
  }
}

///|
test "chunked partition merge lowers without preprocessor macros and sizes scratch" {
  let domain = @physical.PagedHistoryDomain::new(
    rows_per_page=16,
    physical_pages=128,
    maximum_context=2048,
    maximum_sequences=1,
  ).unwrap()
  let lowering = @physical.SparseAttentionLowering::chunked_merge(
    chunk_size=16,
    partitions=16,
    value_dimension=512,
  ).unwrap()
  let generated = @selected_sparse_attention_cuda_source.selected_sparse_source(
    query_heads=8,
    kv_heads=1,
    qk_dimension=512,
    value_dimension=512,
    selected_width=2051,
    maximum_queries=3,
    maximum_history=2048,
    symbol="chunked_history",
    paged_history=domain,
    score_dimension=256,
    lowering~,
  )
  let text = @utf8.decode(generated.source_bytes())
  assert_true(
    text.contains(
      "Ascending-partition 4-way split-K accumulation over chunks of 16",
    ),
  )
  assert_false(text.contains("#ifdef LF_"))
  assert_true(generated.scratch_bytes() > 24L * 32896L)
}
