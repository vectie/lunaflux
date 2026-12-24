///|
/// Typed, digest-verifiable physical artifact contracts shared across the
/// LunaFlux <-> LunaCake boundary. LunaFlux owns these contracts and never
/// imports LunaCake; LunaCake materializes pre-packed shards matching them.
#derive(Debug, Eq)
pub(all) enum PackedArtifactFormat {
  RawSafetensors
  SwizzledNvFp4Bank(arch~ : String, sector_aligned~ : Bool)
  Exl3Mul1Codebook(bits_per_weight_milli~ : Int32, trellis_bits~ : Int32)
  ExternalEngramShard(layer_count~ : Int32)
  QuantizedDenseFp8E4M3
  QuantizedDenseInt8
  DFlash2CompanionQ4(block_width~ : Int32)
}

///|
pub extend PackedArtifactFormat with Eq::{equal, not_equal}

///|
pub extend PackedArtifactFormat with @debug.Debug::{to_repr}

///|
/// Latent KV cache storage contract. `LatentFp8E4M3` halves KV memory vs
/// `LatentBf16`, freeing ~12 GiB per GB10 for 256+ prefill chunks and 4-8x
/// concurrent decode slots.
#derive(Debug, Eq)
pub(all) enum KvCacheContract {
  LatentBf16
  LatentFp8E4M3(scale_granularity~ : Int32)
}

///|
pub extend KvCacheContract with Eq::{equal, not_equal}

///|
pub extend KvCacheContract with @debug.Debug::{to_repr}

///|
/// Memory ingestion policy for pre-packed artifacts. Unified-memory targets
/// (e.g. GB10 128 GiB) can zero-copy mmap page-aligned pre-packed weights,
/// avoiding the ~176 s streamed upload + on-GPU repack path.
#derive(Debug, Eq)
pub(all) enum MemoryMapPolicy {
  StreamedUpload
  UnifiedZeroCopyMmap(alignment_bytes~ : Int64)
}

///|
pub extend MemoryMapPolicy with Eq::{equal, not_equal}

///|
pub extend MemoryMapPolicy with @debug.Debug::{to_repr}

///|
/// Validated LunaCake pre-packed deployment contract.
pub struct PackedArtifactContract {
  priv weight_format : PackedArtifactFormat
  priv dense_format : PackedArtifactFormat
  priv kv_cache : KvCacheContract
  priv map_policy : MemoryMapPolicy
  priv companion_drafter : PackedArtifactFormat?
}

///|
pub fn PackedArtifactContract::new(
  weight_format~ : PackedArtifactFormat,
  dense_format~ : PackedArtifactFormat,
  kv_cache~ : KvCacheContract,
  map_policy~ : MemoryMapPolicy,
  companion_drafter? : PackedArtifactFormat,
) -> PackedArtifactContract raise PrecisionError {
  match kv_cache {
    LatentFp8E4M3(scale_granularity~) =>
      if scale_granularity <= 0 || scale_granularity > 256 {
        raise InvalidGrouping
      }
    LatentBf16 => ()
  }
  match map_policy {
    UnifiedZeroCopyMmap(alignment_bytes~) =>
      if alignment_bytes < 4096L ||
        (alignment_bytes & (alignment_bytes - 1L)) != 0L {
        raise InvalidPadding
      }
    StreamedUpload => ()
  }
  match companion_drafter {
    Some(DFlash2CompanionQ4(block_width~)) =>
      if block_width < 2 || block_width > 8 {
        raise InvalidShape
      }
    Some(_) => raise PayloadMismatch
    None => ()
  }
  { weight_format, dense_format, kv_cache, map_policy, companion_drafter, }
}

///|
pub fn PackedArtifactContract::weight_format(
  self : Self,
) -> PackedArtifactFormat {
  self.weight_format
}

///|
pub fn PackedArtifactContract::dense_format(
  self : Self,
) -> PackedArtifactFormat {
  self.dense_format
}

///|
pub fn PackedArtifactContract::kv_cache(self : Self) -> KvCacheContract {
  self.kv_cache
}

///|
pub fn PackedArtifactContract::map_policy(self : Self) -> MemoryMapPolicy {
  self.map_policy
}

///|
pub fn PackedArtifactContract::companion_drafter(
  self : Self,
) -> PackedArtifactFormat? {
  self.companion_drafter
}

///|
/// Bytes per KV cache element under this contract (2 for BF16, 1 for FP8 E4M3).
pub fn KvCacheContract::element_bytes(self : Self) -> Int64 {
  match self {
    LatentBf16 => 2L
    LatentFp8E4M3(_) => 1L
  }
}

///|
/// Estimated KV cache bytes for `pages * page_tokens * latent_dim * layers`.
pub fn KvCacheContract::cache_bytes(
  self : Self,
  pages~ : Int64,
  page_tokens~ : Int64,
  latent_dim~ : Int64,
  layers~ : Int64,
) -> Int64 {
  pages * page_tokens * latent_dim * layers * self.element_bytes()
}
