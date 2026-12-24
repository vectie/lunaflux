///|
/// Immutable functional decode schedule & numeric policy IR for DeepSeek V4.1
/// Flash 1214. Parsed once at startup from bootstrap env vars (never in the
/// request/token hot path) and explicitly separates exact rewrites from
/// bounded/different numerical programs per docs/ARCHITECTURE.md.

///|
priv struct CalibrationCurve {
  verify_ms : FixedArray[Float]
  draft_ms : Float
  host_ms : Float
}

///|
/// Measured GB10 TP2 (2x Spark) verify[1..6] + draft curve from calibrated runs.
fn CalibrationCurve::default_gb10() -> CalibrationCurve {
  {
    verify_ms: [24.2F, 29.1F, 32.3F, 36.0F, 39.5F, 42.3F],
    draft_ms: 3.73F,
    host_ms: 0.5F,
  }
}

///|
fn CalibrationCurve::cost_for(
  self : CalibrationCurve,
  verify_rows : Int32,
) -> Float {
  let idx = (verify_rows - 1).max(0).min(self.verify_ms.length() - 1)
  self.verify_ms[idx] + self.draft_ms + self.host_ms
}

///|
priv struct L2PrefetchPolicy {
  enabled : Bool
  head_mb : Int32
  dense_mb : Int32
  pace_cycles : Int32
}

///|
priv struct DecodePlan {
  speculative : Bool
  profile : Bool
  // Exact rewrites (bit-identical or algebraically equivalent reductions)
  short_idx_skip : Bool
  fused_tp_scatter : Bool
  fused_gate_up : Bool
  fused_router_group : Bool
  tc_decode_attn : Bool
  fused_down_epilogue : Bool
  prefetch_f : Bool
  split_kv : Int32
  split_min : Int32
  calibrated : Bool
  markov_fp8 : Bool
  pdl : Bool
  // Device-side DSpark staging / adaptive narrow width / calibrated depth
  gpu_draft_stage : Bool
  dspark_narrow : Int32
  calib : CalibrationCurve
  // Side-stream paced L2 weight prefetcher
  l2_prefetch : L2PrefetchPolicy
  // Sharded replicated attention projections (wq_a / wkv)
  shard_replicated : Bool
  // Different numerical programs (explicitly opt-in; off by default for 6/6 BF16 parity)
  fp8_kv : Bool
  fused_down : Bool
  expert_topp : Float
}

///|
fn env_bool(name : String, default : Bool) -> Bool {
  match @env.get_env_var(name) {
    Some("1") | Some("true") => true
    Some("0") | Some("false") => false
    _ => default
  }
}

///|
fn env_int(name : String, default : Int32) -> Int32 {
  match @env.get_env_var(name) {
    Some(s) => @string.parse_int(s) catch { _ => default }
    None => default
  }
}

///|
fn decode_plan(tp : Bool) -> DecodePlan raise {
  let split_kv = if tp { env_int("LUNAFLUX_DECODE_SPLIT_KV", 1) } else { 1 }
  guard split_kv == 1 || split_kv == 2 || split_kv == 4 else {
    fail("Invalid LUNAFLUX_DECODE_SPLIT_KV")
  }
  let split_min = env_int("LUNAFLUX_DECODE_SPLIT_MIN", 128)
  guard split_min >= 0 && split_min <= CAPACITY else {
    fail("Invalid LUNAFLUX_DECODE_SPLIT_MIN")
  }
  let dspark_narrow = env_int("LUNAFLUX_DSPARK_NARROW", 3)
  guard dspark_narrow >= 1 && dspark_narrow <= 5 else {
    fail("Invalid LUNAFLUX_DSPARK_NARROW")
  }
  let l2_enabled = tp && env_bool("LUNAFLUX_L2_PREFETCH", false)
  let expert_topp = match @env.get_env_var("LUNAFLUX_EXPERT_TOPP") {
    Some(s) => Float::from_double(@string.parse_double(s)) catch { _ => 1.0F }
    None => 1.0F
  }
  guard expert_topp > 0.0F && expert_topp <= 1.0F else {
    fail("Invalid LUNAFLUX_EXPERT_TOPP")
  }
  let plan : DecodePlan = {
    speculative: tp && env_bool("LUNAFLUX_SPECULATIVE", true),
    profile: env_bool("LUNAFLUX_PROFILE", false),
    short_idx_skip: tp && env_bool("LUNAFLUX_SHORT_IDX_SKIP", true),
    fused_tp_scatter: tp && env_bool("LUNAFLUX_FUSED_TP_SCATTER", true),
    fused_gate_up: tp && env_bool("LUNAFLUX_FUSED_GATE_UP", false),
    fused_router_group: tp && env_bool("LUNAFLUX_FUSED_ROUTER_GROUP", false),
    tc_decode_attn: tp && env_bool("LUNAFLUX_DECODE_TC_ATTN", true),
    fused_down_epilogue: tp && env_bool("LUNAFLUX_FUSED_DOWN_EPI", true),
    prefetch_f: tp && env_bool("LUNAFLUX_PREFETCH_F", false),
    split_kv,
    split_min,
    calibrated: env_bool("LUNAFLUX_CALIBRATED_DEPTH", false),
    markov_fp8: tp && env_bool("LUNAFLUX_MARKOV_FP8", true),
    pdl: tp && env_bool("LUNAFLUX_PDL", false),
    gpu_draft_stage: tp && env_bool("LUNAFLUX_GPU_DRAFT_STAGE", false),
    dspark_narrow,
    calib: CalibrationCurve::default_gb10(),
    l2_prefetch: {
      enabled: l2_enabled,
      head_mb: env_int("LUNAFLUX_L2_HEAD_MB", 16),
      dense_mb: env_int("LUNAFLUX_L2_DENSE_MB", 12),
      pace_cycles: env_int("LUNAFLUX_L2_PACE_CYCLES", 64),
    },
    shard_replicated: tp && env_bool("LUNAFLUX_SHARD_REPLICATED", false),
    fp8_kv: tp && env_bool("LUNAFLUX_DECODE_FP8_KV", false),
    fused_down: tp && env_bool("LUNAFLUX_FUSED_DOWN", false),
    expert_topp,
  }
  if tp {
    println(
      "decode spec=\{plan.speculative} short_idx_skip=\{plan.short_idx_skip} fused_tp_scatter=\{plan.fused_tp_scatter} fused_gu=\{plan.fused_gate_up} fused_rg=\{plan.fused_router_group} tc_attn=\{plan.tc_decode_attn} fused_down_epi=\{plan.fused_down_epilogue} pf_f=\{plan.prefetch_f} split_kv=\{plan.split_kv} split_min=\{plan.split_min} markov_fp8=\{plan.markov_fp8} pdl=\{plan.pdl} gpu_draft=\{plan.gpu_draft_stage} l2pf=\{plan.l2_prefetch.enabled}/\{plan.l2_prefetch.head_mb}/\{plan.l2_prefetch.dense_mb}/\{plan.l2_prefetch.pace_cycles} fp8_kv=\{plan.fp8_kv} fused_down=\{plan.fused_down} topp=\{plan.expert_topp}",
    )
  }
  plan
}

///|
/// A captured graph cannot switch its partition count on replay.
fn DecodePlan::kv_parts(self : DecodePlan, pos : Int32, rows : Int32) -> Int32 {
  if rows > 6 || pos < self.split_min {
    1
  } else {
    self.split_kv
  }
}

///|
fn DecodePlan::kv_domain(self : DecodePlan) -> String {
  "/paired/\{self.split_kv}/\{self.split_min}/\{self.fused_gate_up}/\{self.fused_down}/\{self.shard_replicated}"
}

///|
/// Pure predicate: when every compressed key fits in the 512-entry shortlist,
/// attend_decode_quad / attend_decode_splitkv reads `j - nw` directly and
/// never consumes `sel`. Skipping index_score + pick_keys is bit-exact.
fn DecodePlan::can_skip_indexer(
  self : DecodePlan,
  layer : Int32,
  pos : Int32,
  rows : Int32,
) -> Bool {
  if !self.short_idx_skip || rows > 6 {
    return false
  }
  let ratio = if layer == 20 { 1 } else { 2 }
  pos + rows <= 512 * ratio
}

///|
/// Pure functional speculative draft depth selector using the calibrated
/// per-width verify + draft latency curve (replaces hardcoded 40.0 / 4.2).
fn DecodePlan::choose_draft_depth(
  self : DecodePlan,
  bytes : Bytes,
  max_width~ : Int32 = 5,
) -> Int32 {
  let limit = max_width.max(0).min(5)
  let mut best = 1.0F / self.calib.cost_for(1)
  let mut width = 0
  let mut probability = 1.0F
  let mut expected = 1.0F
  for j in 0..<limit {
    // Verifying the preceding row already scores the end marker.
    if le(bytes, 4 * (j + 1)) == 1 {
      break
    }
    let p = Float::reinterpret_from_uint(
      le(bytes, 4 * (6 + j)).reinterpret_as_uint(),
    )
    guard p > 0.0F && p <= 1.0F else { break }
    probability *= p
    expected += probability
    let rate = expected / self.calib.cost_for(j + 2)
    if rate > best {
      width = j + 1
      best = rate
    }
  }
  width
}

///|
/// Pure adaptive DSpark draft width: use narrow width (e.g. 3) when the
/// previous step accepted fewer than 2 tokens, else full width (5).
fn DecodePlan::adaptive_dspark_width(
  self : DecodePlan,
  last_accepted : Int32,
) -> Int32 {
  if last_accepted < 2 {
    self.dspark_narrow
  } else {
    5
  }
}

///|
/// One-shot startup packing for decode-only FP8 assets (e.g. Markov head w2).
/// Runs once after weight load, never in the token-step hot path.
fn GPU::pack_decode(g : GPU) -> Unit raise {
  if g.tp < 0 || !g.dec.markov_fp8 {
    return
  }
  let w2 = "mtp.2.markov_head.markov_w2.weight"
  if g.regions.get(w2) is None {
    fail("missing Markov weights")
  }
  g.buffer("fp8/markov_w2", 64640 * 256)
  g.buffer("fp8/markov_w2_scale", 64640 * 4)
  g.launches.clear()
  g.emit(
    "pack_markov_fp8",
    64640,
    [w2, "fp8/markov_w2", "fp8/markov_w2_scale"],
    1,
    1,
    false,
  )
  let q = g.ctx.create_ordered_kernel_executor(
    g.stream,
    g.launches[:],
    policy=OrderedKernelCaptureRequired,
  )
  defer (q.close() catch { _ => () })
  g.launches.clear()
  q.launch_captured()
  q.record_completion()
  finish(q)
  println("decode_pack markov_fp8 bytes=\{64640 * 256 + 64640 * 4}")
}

///|
/// Unified TP2 decode MoE dispatch (rows <= 6) driven purely by DecodePlan.
fn GPU::decode_experts(g : GPU, f : String) -> Unit raise {
  let saved = g.rows
  g.run(
    "transform_h",
    5120 / 128,
    [g.shard, f, "ids", "in", "hx", "token"],
    slots=14,
  )
  let rhb = g.bits.get(f).unwrap_or(6)
  let down_hx = if g.dec.fused_gate_up {
    g.rows = saved * 6
    g.run(
      "mat_moe_gu_fused_hb\{rhb}",
      9,
      [g.shard, f, "u_eid", "u_count", "u_slots", "hx", "hx_down", "link"],
      slots=1,
    )
    g.rows = 16
    g.run(
      "mat_shared_\{saved}_hb10",
      9,
      [g.shard, f, "hx", "shared_split", "link"],
      slots=2,
    )
    g.rows = saved
    g.run("mat_shared_gu_swiglu_transform", 9, [
      g.shard,
      f,
      "shared_split",
      "hx_down",
      "link",
    ])
    "hx_down"
  } else {
    g.rows = saved * 6 * 4
    g.run(
      "mat_moe_gu_hb\{rhb}",
      9,
      [g.shard, f, "u_eid", "u_count", "u_slots", "hx", "split"],
      slots=2,
    )
    g.rows = 16
    g.run(
      "mat_shared_\{saved}_hb10",
      9,
      [g.shard, f, "hx", "shared_split", "link"],
      slots=2,
    )
    g.rows = saved
    g.run(
      "mat_gu_merge_swiglu_transform",
      9,
      [g.shard, f, "ids", "split", "shared_split", "hx", "link"],
      slots=7,
    )
    "hx"
  }
  if g.dec.fused_down {
    g.rows = 4
    g.run(
      "mat_shared_\{saved}_hb10",
      40,
      [g.shard, f, down_hx, "split", "link"],
      slots=1,
    )
    g.rows = saved
    g.run("init_oa_shared", 40, [g.shard, f, "split", "oa_sum"])
    g.rows = saved * 6
    g.run(
      "mat_moe_down_acc_hb\{rhb}",
      40,
      [g.shard, f, "u_eid", "u_count", "u_slots", down_hx, "prob", "oa_sum"],
      slots=1,
    )
    g.rows = saved
  } else {
    g.rows = saved * 6
    g.run(
      "mat_moe_hb\{rhb}",
      40,
      [g.shard, f, "u_eid", "u_count", "u_slots", down_hx, "partial", "link"],
      slots=1,
    )
    g.rows = 4
    g.run(
      "mat_shared_\{saved}_hb10",
      40,
      [g.shard, f, down_hx, "split", "link"],
      slots=1,
    )
    g.rows = saved
    g.run("combine_tp_shared", 40, [
      g.shard,
      f,
      "split",
      "partial",
      "prob",
      "oa_sum",
    ])
  }
  g.exchange_scatter("oa_sum", None)
}
