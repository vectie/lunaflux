///|
test "fused kda step super-op lowers conv, decay, and delta into one kernel" {
  let bytes = @recurrent_block_execution_cuda_source.fused_kda_step_source(
    symbol="glm_kda_0_fused_step",
    heads=16,
    keys=128,
    values=128,
    kernel=4,
    rows=64,
  )
  let text = @utf8.decode(bytes)
  assert_true(
    text.contains("extern \"C\" __global__ void glm_kda_0_fused_step"),
  )
  assert_true(text.contains("float memory_state[128]"))
  assert_true(text.contains("conv_s_q[cs_base+lag]"))
  assert_true(text.contains("delta_state[ds_base+"))
  assert_false(text.contains("#ifdef LF_"))
}
