///|
test "lunacake packed artifact contract validates FP8 KV savings, zero-copy mmap, and DFlash2" {
  let contract = @precision_format.PackedArtifactContract::new(
    weight_format=SwizzledNvFp4Bank(arch="sm_121a", sector_aligned=true),
    dense_format=QuantizedDenseFp8E4M3,
    kv_cache=LatentFp8E4M3(scale_granularity=128),
    map_policy=UnifiedZeroCopyMmap(alignment_bytes=4096L),
    companion_drafter=DFlash2CompanionQ4(block_width=7),
  )
  assert_eq(
    contract.weight_format(),
    @precision_format.PackedArtifactFormat::SwizzledNvFp4Bank(
      arch="sm_121a",
      sector_aligned=true,
    ),
  )
  assert_eq(
    contract.dense_format(),
    @precision_format.PackedArtifactFormat::QuantizedDenseFp8E4M3,
  )
  let bf16_bytes = @precision_format.KvCacheContract::LatentBf16.cache_bytes(
    pages=16385L,
    page_tokens=16L,
    latent_dim=576L,
    layers=11L,
  )
  let fp8_bytes = contract
    .kv_cache()
    .cache_bytes(pages=16385L, page_tokens=16L, latent_dim=576L, layers=11L)
  assert_eq(bf16_bytes, fp8_bytes * 2L)
  assert_eq(
    contract.companion_drafter(),
    Some(
      @precision_format.PackedArtifactFormat::DFlash2CompanionQ4(block_width=7),
    ),
  )

  try
    @precision_format.PackedArtifactContract::new(
      weight_format=RawSafetensors,
      dense_format=RawSafetensors,
      kv_cache=LatentBf16,
      map_policy=UnifiedZeroCopyMmap(alignment_bytes=1024L),
    )
  catch {
    _ => ()
  } noraise {
    _ => fail("expected non-page-aligned mmap rejection")
  }
}
