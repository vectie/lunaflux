///|
/// Pure MoonBit EXL3 `mul1` tensor-stem descriptor for DeepSeek-V4.1-Flash-1214.
/// Every quantized linear projection consists of four coupled tensors:
/// `{stem}.trellis` (I16), `{stem}.suh` (F16), `{stem}.svh` (F16), `{stem}.mul1` (I32).
#derive(Debug, Eq)
pub struct Exl3LinearBinding {
  priv stem : String
  priv input_dim : Int32
  priv output_dim : Int32
  priv bits_per_weight : Int32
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
  bits_per_weight~ : Int32,
) -> Exl3LinearBinding {
  { stem, input_dim, output_dim, bits_per_weight }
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
  (self.input_dim / 16, self.output_dim / 16, 16 * self.bits_per_weight)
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
  for e = start; e < end; e = e + 1 {
    let ep = prefix + "experts.\{e}."
    out.push(Exl3LinearBinding::new(stem=ep + "w1", input_dim=h, output_dim=m, bits_per_weight=3))
    out.push(Exl3LinearBinding::new(stem=ep + "w3", input_dim=h, output_dim=m, bits_per_weight=3))
    out.push(Exl3LinearBinding::new(stem=ep + "w2", input_dim=m, output_dim=h, bits_per_weight=3))
  }
  let sp = prefix + "shared_experts."
  out.push(Exl3LinearBinding::new(stem=sp + "w1", input_dim=h, output_dim=m, bits_per_weight=4))
  out.push(Exl3LinearBinding::new(stem=sp + "w3", input_dim=h, output_dim=m, bits_per_weight=4))
  out.push(Exl3LinearBinding::new(stem=sp + "w2", input_dim=m, output_dim=h, bits_per_weight=4))
  out
}
