///|
fn fixture(
  hidden : Int32,
  heads : Int32,
  dimension : Int32,
  rank : Int32,
) -> @recurrent_block_execution_cuda_source.RecurrentBlockCudaSource raise {
  @recurrent_block_execution_cuda_source.recurrent_block_source(
    @precision.RecurrentBlockPrecision::new(
      @precision.RecurrentDeltaPrecision::new(
        head_count=heads,
        key_dimension=dimension,
        value_dimension=dimension,
        maximum_rows=8,
        maximum_sequences=2,
        cache_slots=4,
        normalization_epsilon=0.000001,
        log_decay_lower_bound=-5.0,
        maximum_state_bytes=16777216L,
      ),
      @precision.CausalConvolutionPrecision::new(
        channel_count=heads * dimension,
        kernel_size=4,
        maximum_rows=8,
        maximum_sequences=2,
        cache_slots=4,
        maximum_state_bytes=196608L,
      ),
      hidden_width=hidden,
      control_rank=rank,
      output_normalization_epsilon=0.000001,
    ),
    symbol_prefix="block",
  )
}

///|
test "full recurrent source uses parallel projections and explicit intermediate rounds" {
  let source = fixture(6, 2, 4, 3)
  let text = @utf8.decode(source.source_bytes())
  assert_false(text.contains("blockIdx.x != 0 || threadIdx.x != 0"))
  assert_true(text.contains("__float2bfloat16_rn(accumulator)"))
  assert_true(text.contains("void block_6("))
  assert_true(text.contains("void block_14("))
  assert_eq(source.plan().frame_bytes(), 1312L)
}

///|
test "export complete recurrent fixture" {
  if @env.get_env_var("LUNA_EXPORT_RECURRENT_BLOCK") != Some("1") {
    return
  }
  println("LUNA_SOURCE_BEGIN block")
  println(@utf8.decode(fixture(6, 2, 4, 3).source_bytes()))
  println("LUNA_SOURCE_END")
}

///|
test "packed partial and its startup permutation have distinct AOT symbols" {
  let plain = fixture(64, 4, 8, 8)
  let plan = @precision.RecurrentBlockPrecision::new(
    plain.plan().delta(),
    plain.plan().convolution(),
    hidden_width=64,
    control_rank=8,
    output_normalization_epsilon=0.000001,
    projection_law=ShapeAwareFloat32,
    publication=ReduceFloat32BeforeRound,
  )
  let packed = @recurrent_block_execution_cuda_source.recurrent_block_source(
    plan,
    symbol_prefix="block",
    packed_output=true,
  )
  assert_eq(plain.symbol(15), "block_15")
  assert_eq(packed.symbol(15), "block_15_k32")
  let text = @utf8.decode(packed.source_bytes())
  assert_true(text.contains("void block_15_k32_pack("))
  assert_true(text.contains("void block_15_k32("))
  assert_true(text.contains("__shfl_down_sync(0xffffffffu,e,i,16)"))
  assert_true(text.contains("__fadd_rn(e,o)"))
  // The K32 lane transpose is self-inverse within each half warp.
  for pair in 0..<16 {
    let logical = pair % 4 * 4 + pair / 4
    assert_eq(logical % 4 * 4 + logical / 4, pair)
  }
}
