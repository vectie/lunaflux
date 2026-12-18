///|
test "coalesced collective copies bits without a floating point expression" {
  let p = @parallel.CoalescedSumPlan::new(
    maximum_rows=64,
    left_width=32768,
    right_width=4096,
  )
  let code = @coalesced_sum_cuda_source.source(p, symbol="batch")
  assert_true(code.contains("unsigned *left"))
  assert_false(code.contains("__fadd"))
  if @env.get_env_var("LUNA_EXPORT_REGIONS") == Some("1") {
    println("LUNA_SOURCE_BEGIN")
    println(code)
    println("LUNA_SOURCE_END")
  }
}

///|
test "warp join requires complete row warps and one lane per pick" {
  fn join(hidden : Int32, selected : Int32, weighted : Bool) -> String {
    @coalesced_sum_cuda_source.local_moe_f32(
      rows=64,
      hidden~,
      experts=288,
      selected~,
      weight_after_down=weighted,
      symbol="join",
    )
  }
  let code = join(4096, 8, true)
  assert_true(code.contains("__reduce_min_sync"))
  assert_true(code.contains("__ffs(__ballot_sync"))
  assert_true(
    code.contains("folded=__fadd_rn(folded,__fmul_rn(value,weights[job]))"),
  )
  assert_true(join(32, 32, false).contains("folded=__fadd_rn(folded,value)"))
  assert_false(join(63, 8, true).contains("LF_WARP_JOIN"))
  assert_false(join(4096, 33, true).contains("LF_WARP_JOIN"))
}
