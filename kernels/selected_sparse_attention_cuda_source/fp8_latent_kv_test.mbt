///|
test "fp8 latent kv codec emits E4M3 pack/unpack kernels in dsa region" {
  let src = @utf8.decode(
    @selected_sparse_attention_cuda_source.fp8_latent_kv_codec_source(
      symbol_prefix="glm_dsa",
      latent_dim=576,
      scale_granularity=128,
    ),
  )
  assert_true(src.contains("// LF_REGION_BEGIN dsa"))
  assert_true(src.contains("glm_dsa_kv_pack_e4m3"))
  assert_true(src.contains("glm_dsa_kv_unpack_e4m3"))
  assert_true(src.contains("__nv_fp8_e4m3"))
  assert_true(src.contains("448.0f"))
}
