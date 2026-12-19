///|
/// All byte offsets include the safetensors prefix and header.
pub struct Tensor {
  file : Int32
  at : Int64
  meta : @st.StreamingSafetensorsTensorMetadata
}

///|
pub struct Projection {
  k : Int32
  n : Int32
  words : Int32
  trellis : Tensor
  input_scale : Tensor
  output_scale : Tensor
  marker : Tensor
}

///|
pub struct Inventory {
  tensors : Map[String, Tensor]
  projections : Map[String, Projection]
  payload : Int64
  expert_bytes_per_rank : Int64
}

///|
fn tensor(
  tensors : Map[String, Tensor],
  name : String,
  dtype : String,
) -> Tensor raise {
  guard tensors.get(name) is Some(t) && t.meta.dtype().tag() == dtype else {
    fail("missing tensor or incorrect dtype: " + name)
  }
  t
}

///|
fn projection(tensors : Map[String, Tensor], name : String) -> Projection raise {
  let w = tensor(tensors, name + ".trellis", "I16")
  let a = tensor(tensors, name + ".suh", "F16")
  let b = tensor(tensors, name + ".svh", "F16")
  let marker = tensor(tensors, name + ".mul1", "I32")
  let shape = w.meta.shape()
  guard shape.length() == 3 &&
    shape[0] <= 1048576L &&
    shape[1] <= 1048576L &&
    shape[2] >= 16L &&
    shape[2] <= 128L &&
    shape[2] % 8L == 0L &&
    a.meta.shape() == ReadOnlyArray::from_array([shape[0] * 16L]) &&
    b.meta.shape() == ReadOnlyArray::from_array([shape[1] * 16L]) &&
    marker.meta.shape().length() == 0 else {
    fail("EXL3 geometry mismatch: " + name)
  }
  {
    k: shape[0].to_int() * 16,
    n: shape[1].to_int() * 16,
    words: shape[2].to_int(),
    trellis: w,
    input_scale: a,
    output_scale: b,
    marker,
  }
}

///|
fn require_matrix(
  m : Map[String, Projection],
  name : String,
  k : Int32,
  n : Int32,
) -> Projection raise {
  guard m.get(name) is Some(p) && p.k == k && p.n == n else {
    fail("missing or incompatible projection: " + name)
  }
  p
}

///|
pub fn Profile::bind(
  self : Profile,
  headers : @st.StreamingSafetensorsInspection,
  names : Array[String],
  index : Json,
) -> Inventory raise {
  guard index is { "weight_map": Object(entries), .. } &&
    names.length() == headers.shard_count() &&
    headers.total_tensor_count() == entries.length() else {
    fail("index and checkpoint counts differ")
  }
  let tensors = Map([])
  let mut payload = 0L
  for i, file in names {
    let shard = headers.shard(i).unwrap()
    payload += shard.payload_byte_count()
    for j in 0..<shard.tensor_count() {
      let meta = shard.tensor(j).unwrap()
      let name = meta.name()
      guard entries.get(name) == Some(Json(file)) && !tensors.contains(name) else {
        fail("unowned or duplicate tensor")
      }
      tensors[name] = Tensor::{
        file: i,
        at: shard.payload_offset() + meta.data_start(),
        meta,
      }
    }
  }
  let projections = Map([])
  for name, _ in tensors {
    if name.has_suffix(".trellis") {
      let key = name[:name.length() - 8].to_owned()
      projections[key] = projection(tensors, key)
    }
  }
  let h = self.hidden_size
  let m = self.moe_intermediate_size
  let embed = tensor(tensors, "embed.weight", "BF16")
  guard embed.meta.shape() ==
    ReadOnlyArray::from_array([self.vocab_size.to_int64(), h.to_int64()]) else {
    fail("embedding geometry mismatch")
  }
  ignore(require_matrix(projections, "head", h, self.vocab_size))
  let mut expert_bytes_per_rank = 0L
  for layer in 0..<self.num_hidden_layers {
    let prefix = "layers.\{layer}."
    for expert in 0..<=self.n_routed_experts {
      let ff = if expert == self.n_routed_experts {
        prefix + "ffn.shared_experts."
      } else {
        prefix + "ffn.experts.\{expert}."
      }
      // Check the TP2 split of the main decoder only. Count FP16 scales
      // at storage precision, including the ones repeated on both ranks.
      for key in ["w1", "w2", "w3"] {
        let (k, n) = if key == "w2" { (m, h) } else { (h, m) }
        let p = require_matrix(projections, ff + key, k, n)
        let second = expert_slice(k, n, p.words, 1)
        let bytes = second.length * second.count
        guard p.trellis.meta.data_end() - p.trellis.meta.data_start() ==
          (2 * bytes).to_int64() else {
          fail("partial TP2 coverage: " + ff + key)
        }
        expert_bytes_per_rank += (bytes + 2 * (second.k + second.n)).to_int64()
      }
    }
    let router = tensor(tensors, prefix + "ffn.gate.weight", "F16")
    guard router.meta.shape() ==
      ReadOnlyArray::from_array([self.n_routed_experts.to_int64(), h.to_int64()]) else {
      fail("router geometry mismatch")
    }
  }
  { tensors, projections, payload, expert_bytes_per_rank, }
}
