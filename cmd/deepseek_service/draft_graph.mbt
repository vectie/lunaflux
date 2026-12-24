///|
fn GPU::dspark_plan(g : GPU) -> @device.OrderedKernelExecutor raise {
  let key = "dspark/\{g.lane}/\{g.dec.markov_fp8}"
  if g.graphs.get(key) is Some(q) {
    return q
  }
  g.launches.clear()
  g.collapsed_next = false
  g.rows = 5
  g.token = "mtp_token"
  g.run("embed", 80, ["token", "embed.weight", "x", "mix", "visual"])
  for m in 0..<3 {
    g.shard = if m == 0 { "shard39" } else { "shard40" }
    let p = "mtp.\{m}."
    let a = p + "attn."
    let f = p + "ffn."
    g.branch(p, "attn")
    g.project(a + "wq_a", "in", "qa", 5120, 1280)
    g.run("q_norm", 1, ["qa", a + "q_norm.weight"])
    g.project(a + "wq_b", "qa", "q", 1280, 32768)
    g.project(a + "wkv", "in", "kv", 5120, 512)
    g.run("mtp_norm_dkv", 1, ["token", "kv", a + "kv_norm.weight", "mtp_dkv"])
    g.run(
      if g.tp >= 0 {
        "mtp_attend_quad"
      } else {
        "mtp_attend"
      },
      if g.tp >= 0 {
        8
      } else {
        64
      },
      ["token", "q", "mtp_ring\{m}", "mtp_dkv", a + "attn_sink", "attention"],
    )
    g.project(a + "wo_a", "attention", "oa", 4096, 1024, slots=8)
    g.project(a + "wo_b", "oa", "out", 8192, 5120)
    g.branch(p, "ffn")
    g.run("f16mv_mtp_gate_5", 32, ["in", f + "gate.weight", "router"], reuse=5)
    g.run("select3_128", 1, ["router", f + "gate.bias", "ids", "prob"])
    g.run(
      "group_experts",
      1,
      ["ids", "u_eid", "u_count", "u_slots", "token"],
      reuse=5,
    )
    g.run(
      "transform_h",
      5120 / 128,
      [g.shard, f, "ids", "in", "hx", "token"],
      slots=14,
    )
    let down_hx = if g.dec.fused_gate_up {
      g.rows = 15
      g.run(
        "mat_moe_gu_fused_hb8",
        9,
        [g.shard, f, "u_eid", "u_count", "u_slots", "hx", "hx_down", "link"],
        slots=1,
      )
      g.rows = 16
      g.run(
        "mat_shared_5_hb8",
        9,
        [g.shard, f, "hx", "shared_split", "link"],
        slots=2,
      )
      g.rows = 5
      g.run("mat_shared_gu_swiglu_transform", 9, [
        g.shard,
        f,
        "shared_split",
        "hx_down",
        "link",
      ])
      "hx_down"
    } else {
      g.rows = 15 * 4
      g.run(
        "mat_moe_gu_hb8",
        9,
        [g.shard, f, "u_eid", "u_count", "u_slots", "hx", "split"],
        slots=2,
      )
      g.rows = 16
      g.run(
        "mat_shared_5_hb8",
        9,
        [g.shard, f, "hx", "shared_split", "link"],
        slots=2,
      )
      g.rows = 5
      g.run(
        "mat_gu_merge_swiglu_transform",
        9,
        [g.shard, f, "ids", "split", "shared_split", "hx", "link"],
        slots=7,
      )
      "hx"
    }
    if g.dec.fused_down_epilogue {
      g.emit(
        "down_fused_hb8_draft",
        40,
        [
          g.shard,
          f,
          "u_eid",
          "u_count",
          "u_slots",
          down_hx,
          "partial",
          "split",
          "prob",
          "down_ticket",
          "oa_sum",
          "link",
        ],
        19,
        1,
        false,
      )
      g.rows = 5
    } else {
      g.rows = 15
      g.run(
        "mat_moe_hb8",
        40,
        [g.shard, f, "u_eid", "u_count", "u_slots", down_hx, "partial", "link"],
        slots=1,
      )
      g.rows = 4
      g.run(
        "mat_shared_5_hb8",
        40,
        [g.shard, f, down_hx, "split", "link"],
        slots=1,
      )
      g.rows = 5
      g.run("combine_tp_shared", 40, [
        g.shard,
        f,
        "split",
        "partial",
        "prob",
        "oa_sum",
      ])
    }
    let next_norm = if m < 2 {
      Some("mtp.\{m + 1}.attn_norm.weight")
    } else {
      Some("mtp.2.norm.weight")
    }
    g.exchange_scatter(
      "oa_sum",
      None,
      prepacked=g.dec.fused_down_epilogue,
      next_norm~,
    )
  }
  guard g.deferred_mix is None else { fail("unjoined draft coefficients") }
  g.shard = "shard39"
  if g.collapsed_next {
    g.collapsed_next = false
  } else {
    g.run("collapse", 1, ["x", "mix", "mtp.2.norm.weight", "in"])
  }
  g.run("transform_h", 5120 / 128, [
    "shard39", "head", "ids", "in", "hx", "token",
  ])
  g.run(
    "mat_head_tp_5",
    64640 / 128,
    ["shard39", "head", "hx", "head_out", "link"],
    reuse=5,
  )
  // The shortlist only affects drafts. The target still verifies every token.
  g.emit("draft_nominate", 253, ["head_out", "draft_ids"], 4, 1, false)
  for r in 0..<5 {
    if g.dec.markov_fp8 {
      g.emit(
        "markov_bias_fp8_\{r}",
        if r == 0 {
          253
        } else {
          64
        },
        [
          "mtp_ids", "mtp.2.markov_head.markov_w1.weight", "fp8/markov_w2", "fp8/markov_w2_scale",
          "head_out", "draft_ids",
        ],
        1,
        1,
        false,
      )
    } else if r > 0 {
      g.emit(
        "draft_correct_\{r}",
        64,
        [
          "mtp_ids", "mtp.2.markov_head.markov_w1.weight", "mtp.2.markov_head.markov_w2.weight",
          "head_out", "draft_ids",
        ],
        1,
        1,
        false,
      )
    } else {
      g.run(
        "markov_tiled_bias_\{r}",
        (64640 + 255) / 256,
        [
          "mtp_ids", "mtp.2.markov_head.markov_w1.weight", "mtp.2.markov_head.markov_w2.weight",
          "head_out",
        ],
        reuse=5,
      )
    }
    g.run("markov_pick_\{r}", 1, ["link", "head_out", "mtp_ids"], reuse=5)
  }
  let q = g.ctx.create_ordered_kernel_executor(
    g.stream,
    g.launches[:],
    policy=OrderedKernelCaptureRequired,
  )
  g.graphs[key] = q
  g.launches.clear()
  q
}

///|
fn GPU::dspark_submit(
  g : GPU,
  seed : Int32,
  pos : Int32,
) -> @device.OrderedKernelExecutor raise {
  let b = @buffer.Buffer()
  for j in 0..<5 {
    let tok = if j == 0 { seed } else { 128799 }
    b.write_int_le(tok | ((g.tp + 1) << 20))
    b.write_int_le(pos + j)
    b.write_int_le(0)
    b.write_int_le(5)
  }
  g.put("mtp_token", b.to_bytes())
  let ids = @buffer.Buffer()
  ids.write_int_le(seed)
  for _ in 0..<10 {
    ids.write_int_le(0)
  }
  g.put("mtp_ids", ids.to_bytes())
  let q = g.dspark_plan()
  q.launch_captured()
  q.record_completion()
  q
}
