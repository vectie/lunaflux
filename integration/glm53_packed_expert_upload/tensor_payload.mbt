///|
/// Rank-local input bytes for the GLM collective plan, excluding protocol
/// overhead. Reductions scale with live query rows. The vocabulary exchange
/// uses the full output capacity even when only one slot emits a token.
pub struct GlmTensorPayload {
  reductions : Int32
  attention_per_row : Int64
  ffn_per_row : Int64
  largest_reduction_per_row : Int64
  vocabulary_per_step : Int64
}

///|
/// Submitted frames indexed by live width minus one. Snapshot outside the
/// decode loop, after the rank has completed the request.
pub fn GlmDecoderStage::submitted_widths(self : Self) -> FixedArray[UInt64] {
  self.decoder.submitted_by_width.copy()
}

///|
pub struct GlmTensorSite {
  layer : Int32
  sublayer : Int32
  sparse : Bool
  bytes_per_row : Int64
}

///|
pub fn GlmDecoderStage::tensor_sites(self : Self) -> Array[GlmTensorSite] {
  let sites = []
  for i, layer in self.decoder.layers {
    for (sublayer, width) in layer.tensor_widths() {
      let element_bytes = match layer.tensor_kind(sublayer) {
        Bf16SumAllReduce | Bf16AllGather => 2L
        F32SumAllReduce | F32AllGather => 4L
      }
      sites.push({
        layer: self.decoder.first_layer + i,
        sublayer,
        sparse: layer is Sparse(_),
        bytes_per_row: width.to_int64() * element_bytes,
      })
    }
  }
  sites
}

///|
/// Offline only. Use the same coalesced boundaries and precision choices
/// that feed tensor_contract, including separate shared-expert sites.
pub fn GlmDecoderStage::tensor_payload(self : Self) -> GlmTensorPayload {
  let mut attention = 0L
  let mut ffn = 0L
  let mut largest = 0L
  let mut count = 0
  for site in self.tensor_sites() {
    count += 1
    if site.sublayer == 0 {
      attention += site.bytes_per_row
    } else {
      ffn += site.bytes_per_row
    }
    largest = largest.max(site.bytes_per_row)
  }
  let vocabulary = match self.text.vocabulary_shard {
    Some(shard) => shard.transfer_width().to_int64() * 4L
    None => 0L
  }
  {
    reductions: count,
    attention_per_row: attention,
    ffn_per_row: ffn,
    largest_reduction_per_row: largest,
    vocabulary_per_step: vocabulary,
  }
}
