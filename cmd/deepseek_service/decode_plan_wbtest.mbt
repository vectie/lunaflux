///|
test "decode plan skips indexer only when all compressed keys fit in 512" {
  let plan : DecodePlan = {
    speculative: true,
    profile: false,
    short_idx_skip: true,
    fused_tp_scatter: true,
    fused_gate_up: true,
    fused_router_group: true,
    tc_decode_attn: true,
    fused_down_epilogue: true,
    prefetch_f: true,
    split_kv: 4,
    split_min: 128,
    calibrated: true,
    markov_fp8: true,
    pdl: false,
    gpu_draft_stage: false,
    dspark_narrow: 3,
    calib: CalibrationCurve::default_gb10(),
    l2_prefetch: { enabled: false, head_mb: 16, dense_mb: 12, pace_cycles: 64, },
    shard_replicated: false,
    fp8_kv: false,
    fused_down: false,
    expert_topp: 1.0F,
  }
  assert_eq(plan.kv_parts(127, 6), 1)
  assert_eq(plan.kv_parts(128, 6), 4)
  assert_eq(plan.kv_parts(512, 7), 1)
  let off = { ..plan, split_kv: 1, }
  assert_eq(off.kv_parts(65536, 6), 1)
  assert_true(off.kv_domain() != plan.kv_domain())
  // Ratio 2 layers (2, 8, 14): compressed count <= 512 up to pos + rows <= 1024
  assert_true(plan.can_skip_indexer(2, 100, 6))
  assert_true(plan.can_skip_indexer(14, 1018, 6))
  assert_false(plan.can_skip_indexer(14, 1019, 6))
  // Layer 20 (ratio 1): compressed count <= 512 up to pos + rows <= 512
  assert_true(plan.can_skip_indexer(20, 506, 6))
  assert_false(plan.can_skip_indexer(20, 507, 6))
  // Prefill rows > 6 never take the decode short-indexer shortcut
  assert_false(plan.can_skip_indexer(2, 100, 32))
}

///|
test "calibrated draft depth prefers deeper drafts than legacy hardcoded heuristic" {
  let plan : DecodePlan = {
    speculative: true,
    profile: false,
    short_idx_skip: true,
    fused_tp_scatter: true,
    fused_gate_up: true,
    fused_router_group: true,
    tc_decode_attn: true,
    fused_down_epilogue: true,
    prefetch_f: true,
    split_kv: 4,
    split_min: 128,
    calibrated: true,
    markov_fp8: true,
    pdl: false,
    gpu_draft_stage: false,
    dspark_narrow: 3,
    calib: CalibrationCurve::default_gb10(),
    l2_prefetch: { enabled: false, head_mb: 16, dense_mb: 12, pace_cycles: 64, },
    shard_replicated: false,
    fp8_kv: false,
    fused_down: false,
    expert_topp: 1.0F,
  }
  let buf = @buffer.Buffer()
  // Seed + 5 non-EOS draft tokens
  for i in 0..<6 {
    buf.write_int_le(100 + i)
  }
  // High confidence (0.85^k): should select full depth 5
  for _ in 0..<5 {
    buf.write_int_le(0.85F.reinterpret_as_uint().reinterpret_as_int())
  }
  assert_eq(plan.choose_draft_depth(buf.to_bytes()), 5)
  // Low confidence (0.10): should stop at 0
  let low = @buffer.Buffer()
  for i in 0..<6 {
    low.write_int_le(100 + i)
  }
  for _ in 0..<5 {
    low.write_int_le(0.10F.reinterpret_as_uint().reinterpret_as_int())
  }
  assert_eq(plan.choose_draft_depth(low.to_bytes()), 0)
  // Adaptive narrow width
  assert_eq(plan.adaptive_dspark_width(0), 3)
  assert_eq(plan.adaptive_dspark_width(1), 3)
  assert_eq(plan.adaptive_dspark_width(2), 5)
}
