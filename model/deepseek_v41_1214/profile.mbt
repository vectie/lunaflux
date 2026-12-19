///|
/// Metadata for the 1214 EXL3 text decoder. Never pass it to V4's FP8 planner.
#derive(FromJson)
pub struct Profile {
  hidden_size : Int32
  vocab_size : Int32
  num_hidden_layers : Int32
  n_routed_experts : Int32
  num_experts_per_tok : Int32
  moe_intermediate_size : Int32
  engram_layer_ids : Array[Int32]
  engram_num_embeddings : Array[Int32]
  engram_compressed_vocab_size : Int32
  engram_n_heads : Int32
  engram_max_ngram_size : Int32
  engram_pad_token_id : Int32
}

///|
pub fn parse(bytes : Bytes) -> Profile raise {
  guard bytes.length() <= 1048576 else { fail("oversize 1214 config") }
  let root = @json_guard.parse_bounded(@utf8.decode(bytes), max_depth=16)
  guard root
    is {
      "architectures": ["DeepseekV41ForCausalLM"],
      "model_type": "deepseek_v41",
      "quantization_config": {
        "quant_method": "exl3",
        "version": "1.7.1",
        "codebook": "mul1",
        "head_bits": 6,
        "mtp_bits": 4,
        ..
      },
      "text_config": text,
      ..
    } &&
    text
    is {
      "model_type": "deepseek_v41_text",
      "num_attention_heads": 64,
      "num_key_value_heads": 1,
      "head_dim": 512,
      "qk_rope_head_dim": 64,
      "n_shared_experts": 1,
      "scoring_func": "sqrtsoftplus",
      "topk_method": "noaux_tc",
      "engram_head_dim": 256,
      "num_nextn_predict_layers": 3,
      "dspark_block_size": 5,
      ..
    } else {
    fail("expected DeepSeek V4.1 1214 EXL3 mul1 metadata")
  }
  let p : Profile = @json.from_json(text)
  guard p.hidden_size == 5120 &&
    p.vocab_size == 129280 &&
    p.num_hidden_layers == 40 &&
    p.n_routed_experts == 384 &&
    p.num_experts_per_tok == 6 &&
    p.moe_intermediate_size == 2304 &&
    p.engram_layer_ids == [1, 14] &&
    p.engram_num_embeddings == [384006168, 384016682] &&
    p.engram_n_heads == 8 &&
    p.engram_max_ngram_size == 4 &&
    p.engram_compressed_vocab_size == 99092 &&
    p.engram_pad_token_id == 2 else {
    fail("incompatible 1214 decoder geometry")
  }
  p
}

///|
fn word(data : Bytes, at : Int32) -> Int32 {
  let mut v = 0
  for i in 0..<4 {
    v = v | (data[at + i].to_int() << (8 * i))
  }
  v
}

///|
/// Match DSENGR01 to its tokenizer/config and check every bucket and lookup.
/// The packed table split in each rank must fall on a prime bucket boundary.
pub fn Profile::check_map(
  self : Profile,
  data : Bytes,
  tokenizer_sha256 : Bytes,
  config_sha256 : Bytes,
) -> Array[Int32] raise {
  let buckets = self.engram_n_heads * (self.engram_max_ngram_size - 1)
  let stride = 40 + 8 * buckets
  let base = 96 + stride * self.engram_layer_ids.length()
  guard data.length() == base + self.vocab_size * 4 &&
    data[0:8] == b"DSENGR01"[:] &&
    word(data, 8) == self.vocab_size &&
    word(data, 12) == self.engram_compressed_vocab_size &&
    word(data, 16) == word(data, base + 4 * self.engram_pad_token_id) &&
    word(data, 20) == self.engram_max_ngram_size &&
    word(data, 24) == self.engram_n_heads &&
    word(data, 28) == self.engram_layer_ids.length() &&
    data[32:64] == tokenizer_sha256[:] &&
    data[64:96] == config_sha256[:] else {
    fail("token map does not match the source")
  }
  let split = []
  for i, layer in self.engram_layer_ids {
    let at = 96 + stride * i
    let rows = self.engram_num_embeddings[i]
    guard word(data, at) == layer && word(data, at + 4) == rows else {
      fail("Engram layer mismatch")
    }
    let mut sum = 0
    for b in 0..<buckets {
      let width = word(data, at + 40 + b * 4)
      guard word(data, at + 40 + (buckets + b) * 4) == sum &&
        width > 0 &&
        width <= rows - sum else {
        fail("Engram bucket range mismatch")
      }
      sum += width
      if b + 1 == buckets / 2 {
        split.push(sum)
      }
    }
    guard sum == rows else { fail("incomplete Engram buckets") }
  }
  let mut keys = 0
  for i in 0..<self.vocab_size {
    let key = word(data, base + 4 * i)
    guard key >= 0 && key <= keys else { fail("invalid Engram key") }
    if key == keys {
      keys += 1
    }
  }
  guard keys == self.engram_compressed_vocab_size else {
    fail("missing Engram keys")
  }
  split
}

///|
pub fn check_table(
  header : Bytes,
  layer~ : Int32,
  lo~ : Int32,
  hi~ : Int32,
  total~ : Int32,
  size~ : Int64,
) -> Unit raise {
  // Little-endian 0x31344E4531565344 in the rank files.
  guard header.length() == 48 &&
    header[:8] == b"DSV1EN41"[:] &&
    lo >= 0 &&
    hi > lo &&
    hi <= total &&
    size == 4096L + (hi - lo).to_int64() * 264L else {
    fail("invalid packed Engram length or magic")
  }
  for i, n in [layer, lo, hi, total, 264] {
    guard word(header, 8 + 8 * i) == n && word(header, 12 + 8 * i) == 0 else {
      fail("Engram header disagrees with local rank")
    }
  }
}
