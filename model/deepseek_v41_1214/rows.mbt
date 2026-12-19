///|
/// Resolve text bigram, trigram and four-gram heads at the last token.
/// History is chronological and contains only the current contiguous text
/// segment. Use the suffix after a masked position or an accepted draft.
pub fn Profile::engram_rows(
  self : Profile,
  checked_map : Bytes,
  layer_index : Int32,
  history : ArrayView[Int32],
) -> Array[Int32] raise {
  let order = self.engram_max_ngram_size
  let heads = self.engram_n_heads
  let cols = (order - 1) * heads
  let stride = 8 + order * 8 + cols * 8
  let lookup = 96 + stride * self.engram_layer_ids.length()
  guard order == 4 &&
    heads == 8 &&
    history.length() > 0 &&
    layer_index >= 0 &&
    layer_index < self.engram_layer_ids.length() &&
    checked_map.length() == lookup + self.vocab_size * 4 else {
    fail("Engram input")
  }
  let layer = 96 + stride * layer_index
  let base = layer + 8 + 8 * order
  let mut state = 0UL
  let out = Array::make(cols, 0)
  for j in 0..<order {
    let raw = if j < history.length() {
      history[history.length() - 1 - j]
    } else {
      self.engram_pad_token_id
    }
    guard raw >= 0 && raw < self.vocab_size else {
      fail("Engram token outside vocabulary")
    }
    let key = word(checked_map, lookup + 4 * raw)
    let at = layer + 8 + j * 8
    let a = word(checked_map, at).reinterpret_as_uint().to_uint64()
    let b = word(checked_map, at + 4).reinterpret_as_uint().to_uint64()
    state = state ^ (key.to_uint64() * (a | (b << 32)))
    if j == 0 {
      continue
    }
    for h in 0..<heads {
      let slot = (j - 1) * heads + h
      let width = word(checked_map, base + 4 * slot)
      let offset = word(checked_map, base + 4 * (cols + slot))
      guard width > 0 &&
        offset >= 0 &&
        width <= self.engram_num_embeddings[layer_index] - offset else {
        fail("Engram span")
      }
      out[slot] = offset + (state % width.to_uint64()).to_int()
    }
  }
  out
}

///|
/// Each physical row packs all 256 FP8 E4M3 values followed by eight
/// UE8M0 scales. One scale applies to 32 consecutive values.
pub fn decode_row(data : Bytes) -> Array[Float] raise {
  guard data.length() == 264 else { fail("Engram row length") }
  let values = Array::make(256, 0.0F)
  for block in 0..<8 {
    let scale = data[256 + block].to_int()
    guard scale != 255 else { fail("reserved Engram scale") }
    let factor = Float::reinterpret_from_uint(
      if scale == 0 {
        0x00400000U
      } else {
        scale.reinterpret_as_uint() << 23
      },
    )
    for j in 0..<32 {
      let i = 32 * block + j
      let result = Float::from_double(@fp8.decode_finite_fp8_e4m3(data[i])) *
        factor
      guard !result.is_inf() else { fail("Engram overflow") }
      values[i] = result
    }
  }
  values
}
