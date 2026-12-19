///|
/// Layer 45. Build K/V for all previously committed positions but run the
/// query and nine expert paths only for the last, requested prediction.
fn ProposalHead::bind_mtp(
  self : Self,
  w : DraftWeights,
  stream : @device.Stream,
  residual : @device.Allocation,
  embed : @device.Allocation,
  norm : @device.Allocation,
  lo : @device.Allocation,
  hi : @device.Allocation,
) -> Unit raise {
  let p = "model.language_model.layers.45."
  let a = p + "self_attn."
  let m = p + "mlp."
  let c = self.control.unwrap()
  let pair = self.alloc(32L * 8192L * 2L)
  let x = self.alloc(32L * 4096L * 2L)
  let y = self.alloc(x.byte_count())
  let kv = self.alloc(32L * 512L * 2L)
  let expanded = self.alloc(32L * 32768L * 2L)
  let cache = self.alloc(2048L * 32768L * 2L)
  let last = self.alloc(8192L)
  let pair_weights = [
    residual,
    norm,
    embed,
    self.weight(w, p + "enorm.weight", [4096L]),
    self.weight(w, p + "hnorm.weight", [4096L]),
    pair,
    c,
    last,
  ]
  self.op("mtp_pair", 32, 1, pair_weights)
  self.mv(w, p + "eh_proj.weight", 4096, 8192, pair, x, 32)
  self.rms(w, p + "input_layernorm.weight", 4096, x, y, 32)
  self.mv(w, a + "kv_a_proj_with_mqa.weight", 512, 4096, y, kv, 32)
  self.rms(w, a + "kv_a_layernorm.weight", 512, kv, kv, 32)
  self.mv(w, a + "kv_b_proj.weight", 32768, 512, kv, expanded, 32)
  self.op("store", 128, 32, [expanded, cache, c])
  let ingestion = self.launches.copy()
  let continuation = self.launches.copy()
  self.seal(stream)
  let h = self.alloc(8192L)
  let q = self.alloc(16384L * 2L)
  let attended = self.alloc(q.byte_count())
  self.op("last", 16, 1, [x, h, c])
  self.op("last", 16, 1, [y, last, c])
  self.mv(w, a + "q_a_proj.weight", 1536, 4096, last, kv, 1)
  self.rms(w, a + "q_a_layernorm.weight", 1536, kv, kv, 1)
  self.mv(w, a + "q_b_proj.weight", 16384, 1536, kv, q, 1)
  self.op("mla", 64, 1, [q, cache, attended, c])
  self.mv(w, a + "o_proj.weight", 4096, 16384, attended, x, 1)
  self.op("add", 16, 1, [h, x])
  self.rms(w, p + "post_attention_layernorm.weight", 4096, h, last, 1)
  let ids = self.alloc(32L)
  let mix = self.alloc(32L)
  let (packed, scale, global) = self.expert_bank(w)
  self.mv(w, m + "gate.weight", 288, 4096, last, y, 1)
  self.op("route", 1, 1, [
    y,
    self.weight(w, m + "gate.e_score_correction_bias", [288L], dtype="F32"),
    ids,
    mix,
  ])
  self.op("expert_gate_up", 256, 8, [packed, scale, global, ids, last, q])
  self.op("expert0", 512, 8, [packed, scale, global, ids, q, y])
  let shared = m + "shared_experts."
  self.mv(w, shared + "gate_proj.weight", 2048, 4096, last, q, 1)
  self.mv(w, shared + "up_proj.weight", 2048, 4096, last, attended, 1)
  self.op("gate", 8, 1, [q, attended])
  self.mv(w, shared + "down_proj.weight", 4096, 2048, q, x, 1)
  self.op("merge", 16, 1, [h, x, y, mix])
  self.rms(w, p + "shared_head.norm.weight", 4096, h, last, 1)
  if self.shard is Some(shard) {
    continuation.append(self.launches)
    self.seal(stream)
    self.launches.append(continuation)
    self.seal(stream)
    self.bind_shard(shard, last, lo, hi, stream)
    // All later ingest graphs reuse the same weights, buffers and kernels.
    // Only the first argument (target residual) advances by 32 rows.
    for stripe in 1..<(self.target_rows / 32) {
      guard self.queues.length() == ingest_queue(stripe) else {
        fail("unexpected shard graph layout")
      }
      self.op("mtp_pair", 32, 1, pair_weights, offsets=[
        (0, stripe.to_int64() * 32L * 16384L * 2L),
      ])
      for i in 1..<ingestion.length() {
        self.launches.push(ingestion[i])
      }
      self.seal(stream)
    }
    return
  }
  let logits = self.alloc(154880L * 4L)
  if self.local_q4 {
    self.op("vocab4", 19360, 1, [last, lo, hi, logits])
  } else {
    self.op(if self.draft_int8 { "vocab8" } else { "vocab" }, 19360, 1, [
      last, lo, hi, logits, c,
    ])
  }
  let winners = self.alloc(256L * 4L)
  self.op("mtp_blocks", 256, 1, [logits, winners])
  self.op("mtp_next", 1, 1, [logits, winners, self.result.unwrap(), c])
  // Capture the full continuation once. Queuing this after the first two
  // graphs introduces no per-step device-to-host token transfer.
  continuation.append(self.launches)
  self.seal(stream)
  self.launches.append(continuation)
  self.seal(stream)
  for stripe in 1..<(self.target_rows / 32) {
    guard self.queues.length() == ingest_queue(stripe, sharded=false) else {
      fail("unexpected local_q4 graph layout")
    }
    self.op("mtp_pair", 32, 1, pair_weights, offsets=[
      (0, stripe.to_int64() * 32L * 16384L * 2L),
    ])
    for i in 1..<ingestion.length() {
      self.launches.push(ingestion[i])
    }
    self.seal(stream)
  }
}
