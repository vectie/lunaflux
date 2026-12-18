///|
test "parallel grouped selection retains selected-order arithmetic" {
  let source = @grouped_routing_cuda_source.grouped_choice_and_selected_weight_f32_source(
    routed_expert_count=288,
    group_count=8,
    group_score_topk=2,
    selected_group_count=4,
    experts_per_token=8,
    normalize=true,
    scaling=2.5,
    maximum_rows=17,
    function_symbol="route_new",
  )
  let text = @utf8.decode(source.parallel_source_bytes())
  assert_true(text.contains("__syncthreads"))
  assert_true(text.contains("denominator=__fadd_rn"))
  assert_true(text.contains("e<ids[lane]"))
  if @env.get_env_var("LUNA_EXPORT_SHAPE_AWARE") == Some("1") {
    let old = @grouped_routing_cuda_source.grouped_choice_and_selected_weight_f32_source(
      routed_expert_count=288,
      group_count=8,
      group_score_topk=2,
      selected_group_count=4,
      experts_per_token=8,
      normalize=true,
      scaling=2.5,
      maximum_rows=17,
      function_symbol="route_old",
    )
    println("LUNA_SOURCE_BEGIN")
    println(@utf8.decode(old.source_bytes()))
    println(text)
    println("LUNA_SOURCE_END")
  }
}

///|
test "all groups eligible uses stable warp selection without serial group scans" {
  for experts in [287, 288, 512, 513] {
    let route = @grouped_routing_cuda_source.grouped_choice_and_selected_weight_f32_source(
      routed_expert_count=experts,
      group_count=1,
      group_score_topk=2,
      selected_group_count=1,
      experts_per_token=8,
      normalize=true,
      scaling=2.5,
      maximum_rows=32,
      function_symbol="choose",
    )
    let source = @utf8.decode(route.parallel_source_bytes())
    assert_eq(source.contains("group_scores["), experts > 512)
    assert_eq(source.contains("__reduce_min_sync"), experts <= 512)
    assert_true(source.contains("denominator=__fadd_rn"))
    assert_true(source.contains("selected_indices[output_base+slot]"))
  }
}
