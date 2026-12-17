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
/// Offline only. Use the same coalesced boundaries and precision choices
/// that feed tensor_contract, including separate shared-expert sites.
pub fn GlmDecoderStage::tensor_payload(self : Self) -> GlmTensorPayload {
  let mut attention = 0L
  let mut ffn = 0L
  let mut largest = 0L
  let mut count = 0
  for layer in self.decoder.layers {
    for (sublayer, width) in layer.tensor_widths() {
      let element_bytes = match layer.tensor_kind(sublayer) {
        Bf16SumAllReduce | Bf16AllGather => 2L
        F32SumAllReduce | F32AllGather => 4L
      }
      let bytes = width.to_int64() * element_bytes
      count += 1
      if sublayer == 0 {
        attention += bytes
      } else {
        ffn += bytes
      }
      largest = largest.max(bytes)
    }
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
