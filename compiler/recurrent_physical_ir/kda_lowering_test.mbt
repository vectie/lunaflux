///|
test "kda lowering couples weight layout and decode specialization" {
  let triple = @recurrent_physical_ir.KdaLowering::new(
    decode_lowering=FixedTriple(true),
    fused_conv_delta=true,
  )
  assert_eq(triple.narrow_max_rows(), 3)
  assert_true(triple.uses_fixed_triple())
  assert_true(triple.uses_pair_fp32())
  assert_true(triple.fused_conv_delta())
  assert_eq(triple.packer_symbol("glm_kda_out"), "glm_kda_out_pack")

  let single = @recurrent_physical_ir.KdaLowering::new(
    decode_lowering=SingleRowOnly,
  )
  assert_eq(single.narrow_max_rows(), 1)
  assert_false(single.uses_fixed_triple())
  assert_false(single.uses_pair_fp32())
}
