///|
priv struct ProposalCache {
  k : @device.Allocation
  v : @device.Allocation
  kn : @device.Allocation
  ring : @device.Allocation
}

///|
/// The same K/V weights serve the context and block passes. Only the former
/// writes the ring. Each block always has eight rows, even for a narrow verify.
fn ProposalHead::bind_flash(
  self : Self,
  w : DraftWeights,
  stream : @device.Stream,
  embed : @device.Allocation,
  lo : @device.Allocation,
  hi : @device.Allocation,
) -> Unit raise {
  let c = self.control.unwrap()
  let x = self.alloc(32L * 4096L * 2L)
  let y = self.alloc(x.byte_count())
  let z = self.alloc(x.byte_count())
  let k = self.alloc(32L * 1024L * 2L)
  let v = self.alloc(k.byte_count())
  let caches : Array[ProposalCache] = []
  self.mv(w, "fc.weight", 4096, 20480, self.taps.unwrap(), x, 32)
  self.rms(w, "hidden_norm.weight", 4096, x, y, 32)
  for i in 0..<5 {
    let p = "layers.\{i}.self_attn."
    let bank = ProposalCache::{
      k: self.weight(w, p + "k_proj.weight", [1024L, 4096L]),
      v: self.weight(w, p + "v_proj.weight", [1024L, 4096L]),
      kn: self.weight(w, p + "k_norm.weight", [128L]),
      ring: self.alloc(2048L * 1024L * 4L),
    }
    caches.push(bank)
    self.op("mv4096", 128, 32, [bank.k, y, k, c])
    self.op("mv4096", 128, 32, [bank.v, y, v, c])
    self.op("remember", 8, 32, [k, v, bank.kn, bank.ring, c], threads=64)
  }
  self.seal(stream)
  let dynamic_weights = self.alloc(8L * 1024L * 2L)
  let q = self.alloc(8L * 4096L * 2L)
  let gate = self.alloc(8L * 12288L * 2L)
  let up = self.alloc(gate.byte_count())
  self.op("mask", 16, 8, [embed, x, c])
  for i, bank in caches {
    let p = "layers.\{i}."
    let a = p + "self_attn."
    let conv = p + "attention_conv."
    let base = self.weight(w, conv + "base_kernel", [2L, 2L, 4096L])
    self.rms(w, p + "input_layernorm.weight", 4096, x, y, 8)
    self.mv(
      w,
      conv + "kernel_projection.weight",
      1024,
      4096,
      y,
      dynamic_weights,
      8,
    )
    self.op("pre", 16, 8, [y, dynamic_weights, base, z])
    self.mv(w, a + "q_proj.weight", 4096, 4096, z, q, 8)
    self.op("mv4096", 128, 8, [bank.k, z, k, c])
    self.op("mv4096", 128, 8, [bank.v, z, v, c])
    self.op(
      "rotate",
      32,
      8,
      [q, self.weight(w, a + "q_norm.weight", [128L]), c],
      threads=64,
    )
    self.op("rotate", 8, 8, [k, bank.kn, c], threads=64)
    self.op("flash", 32, 8, [q, k, v, bank.ring, y, c], threads=32)
    self.mv(w, a + "o_proj.weight", 4096, 4096, y, z, 8)
    self.op("post", 16, 8, [z, dynamic_weights, base, x], offsets=[(2, 16384L)])
    let ff = p + "mlp_conv."
    let kernel = self.weight(w, ff + "base_kernel", [2L, 2L, 4096L])
    self.rms(w, p + "post_attention_layernorm.weight", 4096, x, y, 8)
    self.mv(
      w,
      ff + "kernel_projection.weight",
      1024,
      4096,
      y,
      dynamic_weights,
      8,
    )
    self.op("pre", 16, 8, [y, dynamic_weights, kernel, z])
    self.mv(w, p + "mlp.gate_proj.weight", 12288, 4096, z, gate, 8)
    self.mv(w, p + "mlp.up_proj.weight", 12288, 4096, z, up, 8)
    self.op("gate", 48, 8, [gate, up])
    self.mv(w, p + "mlp.down_proj.weight", 4096, 12288, gate, z, 8)
    self.op("post", 16, 8, [z, dynamic_weights, kernel, x], offsets=[
      (2, 16384L),
    ])
  }
  self.rms(w, "norm.weight", 4096, x, y, 8)
  let pred = self.weight(w, "candidate_selector.predecessor_codebook", [
    154880L, 256L,
  ])
  let succ = self.weight(w, "candidate_selector.successor_codebook", [
    154880L, 256L,
  ])
  let logits = self.alloc(7L * 154880L * 4L)
  let ids = self.alloc(7L * 16L * 4L)
  let values = self.alloc(ids.byte_count())
  self.mv(
    w,
    "candidate_selector.hidden_projection.weight",
    256,
    4096,
    y,
    z,
    7,
    offset=8192L,
  )
  self.op("vocab", 19360, 7, [y, lo, hi, logits, c], offsets=[(0, 8192L)])
  self.op("best", 1, 7, [logits, ids, values, c])
  self.op("select", 1, 1, [ids, values, z, pred, succ, self.result.unwrap(), c])
}
