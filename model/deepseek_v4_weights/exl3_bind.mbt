///|
/// Pure MoonBit EXL3 1.7.1 `mul1` tensor-stem descriptor for DeepSeek-V4.1-Flash-1214.
/// Every quantized linear projection consists of four coupled tensors:
/// `{stem}.trellis` (I16 [K/16, N/16, trellis_words_u16]), `{stem}.suh` (F16 [K]),
/// `{stem}.svh` (F16 [N]), `{stem}.mul1` (I32 []).
/// Supports fractional bit rates (`40` -> 2.5 bpw) and integer rates (`48` -> 3 bpw,
/// `64` -> 4 bpw, `80` -> 5 bpw, `96` -> 6 bpw).
#derive(Debug, Eq)
pub struct Exl3LinearBinding {
  priv stem : String
  priv input_dim : Int32
  priv output_dim : Int32
  priv trellis_words_u16 : Int32
}

///|
pub extend Exl3LinearBinding with Eq::{equal, not_equal}

///|
pub extend Exl3LinearBinding with @debug.Debug::{to_repr}

///|
pub fn Exl3LinearBinding::new(
  stem~ : String,
  input_dim~ : Int32,
  output_dim~ : Int32,
  trellis_words_u16~ : Int32,
) -> Exl3LinearBinding {
  { stem, input_dim, output_dim, trellis_words_u16, }
}

///|
pub fn Exl3LinearBinding::trellis_name(self : Self) -> String {
  self.stem + ".trellis"
}

///|
pub fn Exl3LinearBinding::suh_name(self : Self) -> String {
  self.stem + ".suh"
}

///|
pub fn Exl3LinearBinding::svh_name(self : Self) -> String {
  self.stem + ".svh"
}

///|
pub fn Exl3LinearBinding::mul1_name(self : Self) -> String {
  self.stem + ".mul1"
}

///|
pub fn Exl3LinearBinding::trellis_shape(self : Self) -> (Int32, Int32, Int32) {
  (self.input_dim / 16, self.output_dim / 16, self.trellis_words_u16)
}

///|
pub fn Exl3LinearBinding::trellis_bytes(self : Self) -> Int64 {
  (self.input_dim / 16).to_int64() *
  (self.output_dim / 16).to_int64() *
  self.trellis_words_u16.to_int64() *
  2L
}

///|
/// Enumerate all EXL3 `mul1` routed + shared expert bindings for one
/// DeepSeek-V4.1-Flash-1214 decoder layer partitioned across TP ranks.
pub fn exl3_layer_expert_bindings(
  spec : @deepseek_v4_spec.DeepSeekV4ModelSpec,
  layer_index~ : Int32,
  rank~ : Int32,
  world_size~ : Int32,
) -> Array[Exl3LinearBinding] {
  let out : Array[Exl3LinearBinding] = []
  let prefix = "layers.\{layer_index}.ffn."
  let h = spec.hidden_size()
  let m = spec.moe_intermediate_size()
  let total = spec.routed_expert_count()
  let per_rank = total / world_size
  let start = rank * per_rank
  let end = start + per_rank
  let expert_words = if layer_index < 21 { 48 } else { 40 }
  for e = start; e < end; e = e + 1 {
    let ep = prefix + "experts.\{e}."
    out.push(
      Exl3LinearBinding::new(
        stem=ep + "w1",
        input_dim=h,
        output_dim=m,
        trellis_words_u16=expert_words,
      ),
    )
    out.push(
      Exl3LinearBinding::new(
        stem=ep + "w3",
        input_dim=h,
        output_dim=m,
        trellis_words_u16=expert_words,
      ),
    )
    out.push(
      Exl3LinearBinding::new(
        stem=ep + "w2",
        input_dim=m,
        output_dim=h,
        trellis_words_u16=expert_words,
      ),
    )
  }
  let sp = prefix + "shared_experts."
  out.push(
    Exl3LinearBinding::new(
      stem=sp + "w1",
      input_dim=h,
      output_dim=m,
      trellis_words_u16=80,
    ),
  )
  out.push(
    Exl3LinearBinding::new(
      stem=sp + "w3",
      input_dim=h,
      output_dim=m,
      trellis_words_u16=80,
    ),
  )
  out.push(
    Exl3LinearBinding::new(
      stem=sp + "w2",
      input_dim=m,
      output_dim=h,
      trellis_words_u16=80,
    ),
  )
  out
}

///|
/// Enumerate all EXL3 `mul1` attention linear projections for one
/// DeepSeek-V4.1-Flash-1214 decoder layer (all 5.0 bpw = 80 u16 words/tile).
pub fn exl3_layer_attention_bindings(
  spec : @deepseek_v4_spec.DeepSeekV4ModelSpec,
  layer_index~ : Int32,
) -> Array[Exl3LinearBinding] {
  let prefix = "layers.\{layer_index}.attn."
  let h = spec.hidden_size()
  let q_rank = spec.q_lora_rank()
  let heads = spec.attention_head_count()
  let head_dim = spec.head_dimension()
  let o_rank = spec.o_lora_rank()
  let o_groups = spec.output_group_count()
  let out : Array[Exl3LinearBinding] = [
    Exl3LinearBinding::new(
      stem=prefix + "wq_a",
      input_dim=h,
      output_dim=q_rank,
      trellis_words_u16=80,
    ),
    Exl3LinearBinding::new(
      stem=prefix + "wq_b",
      input_dim=q_rank,
      output_dim=heads * head_dim,
      trellis_words_u16=80,
    ),
    Exl3LinearBinding::new(
      stem=prefix + "wkv",
      input_dim=h,
      output_dim=head_dim,
      trellis_words_u16=80,
    ),
    Exl3LinearBinding::new(
      stem=prefix + "wo_b",
      input_dim=o_groups * o_rank,
      output_dim=h,
      trellis_words_u16=80,
    ),
  ]
  for s = 0; s < o_groups; s = s + 1 {
    out.push(
      Exl3LinearBinding::new(
        stem=prefix + "wo_a.slice.\{s}",
        input_dim=heads / o_groups * head_dim,
        output_dim=o_rank,
        trellis_words_u16=80,
      ),
    )
  }
  out
}
