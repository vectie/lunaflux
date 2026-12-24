///|
fn GPU::compress(g : GPU, l : Int32, src : Int32, a : String) -> Unit raise {
  let cache = "cache\{src}"
  if l == src {
    let c = a + "compressor."
    if g.tp >= 0 && g.rows >= KEEP {
      g.run(
        "f16mv_mma32",
        8,
        ["in", c + "wkv.weight", "pooled", "token"],
        reuse=32,
      )
    } else if g.rows > 1 {
      g.run(
        "f16mv_n",
        64,
        ["in", c + "wkv.weight", "pooled", "token"],
        reuse=g.rows,
      )
    } else {
      g.run("f16mv", 64, ["in", c + "wkv.weight", "pooled"])
    }
    if l != 20 {
      if g.tp >= 0 && g.rows >= KEEP {
        g.run(
          "f16mv_mma32",
          8,
          ["in", c + "wgate.weight", "scores", "token"],
          reuse=32,
        )
      } else if g.rows > 1 {
        g.run(
          "f16mv_n",
          64,
          ["in", c + "wgate.weight", "scores", "token"],
          reuse=g.rows,
        )
      } else {
        g.run("f16mv", 64, ["in", c + "wgate.weight", "scores"])
      }
      g.run("pool2", 2, [
        "token",
        "pooled",
        "scores",
        c + "ape",
        "carry\{l}",
        "pooled",
      ])
    }
    g.run("save_kv", 2, ["token", "pooled", c + "norm.weight", cache])
    if g.dec.fp8_kv {
      g.run("save_kv_fp8_row", 2, ["token", cache, "cache_fp8_\{src}"])
    }
    // Populate the key index even while every row fits in the shortlist.
    if g.tp >= 0 && g.rows >= KEEP {
      g.run(
        "f16mv_mma32",
        2,
        ["pooled", a + "indexer.wk.weight", "ik", "token"],
        reuse=32,
      )
    } else if g.rows > 1 {
      g.run(
        "f16mv_n",
        16,
        ["pooled", a + "indexer.wk.weight", "ik", "token"],
        reuse=g.rows,
      )
    } else {
      g.run("f16mv", 16, ["pooled", a + "indexer.wk.weight", "ik"])
    }
    g.run("index_key", 1, [
      "token",
      "ik",
      a + "indexer.k_norm.weight",
      "keys\{src}",
    ])
  }
}

///|
fn GPU::attention(
  g : GPU,
  l : Int32,
  p : String,
  sparse : Bool,
  direct : Bool,
  boundary : String?,
  replay : Bool,
  pos : Int32,
) -> Unit raise {
  guard !replay || (g.rows == KEEP && l >= 20) else {
    fail("invalid decoder replay extent")
  }
  g.branch(p, "attn")
  let a = p + "attn."
  let slot = if g.tp >= 0 { l } else { l % 20 }
  let win = "window\{slot}"
  // Keep 127 prior keys for one strip, or two CHUNK windows for paired requests.
  let wide = g.batch.second < 0 && g.rows + KEEP > RING_BYTES / 1024
  let fused_qakv = g.tp >= 0 &&
    g.rows == 6 &&
    !wide &&
    !replay &&
    g.split_k &&
    g.bits.get(a + "wq_a").unwrap_or(10) == 10 &&
    g.bits.get(a + "wkv").unwrap_or(10) == 10
  let overlap_kv = fused_qakv && !g.dec.fp8_kv
  if wide {
    g.emit("window_begin", 1, ["token", win, "linear_kv"], 128, 1, false)
  }
  let window_arg = if wide { "linear_kv" } else { win }
  if fused_qakv {
    g.emit(
      "transform_h_qakv",
      40,
      [g.shard, a + "wq_a", a + "wkv", "in", "hx"],
      6,
      2,
      false,
    )
    g.emit(
      "reduce_decode_qakv",
      56,
      [g.shard, a + "wq_a", a + "wkv", "hx", "split"],
      1,
      1,
      false,
    )
    g.emit(
      "mat_decode_finish_qakv",
      14,
      [g.shard, a + "wq_a", a + "wkv", "split", "qa", "kv"],
      6,
      1,
      false,
    )
    if overlap_kv {
      g.run("lf_overlap_save_kv", 1, [
        "token",
        "kv",
        a + "kv_norm.weight",
        window_arg,
      ])
    } else {
      g.run("save_kv", 1, ["token", "kv", a + "kv_norm.weight", window_arg])
      if g.dec.fp8_kv {
        g.run("save_kv_fp8_row", 1, ["token", win, "window_fp8_\{slot}"])
      }
    }
    g.run("q_norm", 1, ["qa", a + "q_norm.weight"])
    g.project(a + "wq_b", "qa", "q", 1280, 32768)
    if overlap_kv {
      g.emit("lf_join_mix", 1, ["token"], 1, 1, false)
    }
  } else {
    g.project(a + "wq_a", "in", "qa", 5120, 1280)
    g.run("q_norm", 1, ["qa", a + "q_norm.weight"])
    g.project(a + "wq_b", "qa", "q", 1280, 32768)
    g.project(a + "wkv", "in", "kv", 5120, 512)
    g.run("save_kv", if wide { 3 } else { 1 }, [
      "token",
      "kv",
      a + "kv_norm.weight",
      window_arg,
    ])
    if !wide && g.dec.fp8_kv {
      g.run("save_kv_fp8_row", 1, ["token", win, "window_fp8_\{slot}"])
    }
  }
  let src = if l >= 20 {
    20
  } else if l >= 14 {
    14
  } else if l >= 8 {
    8
  } else {
    2
  }
  let cache = "cache\{src}"
  if !replay {
    g.compress(l, src, a)
  }
  if sparse && index_layer(l) && !g.dec.can_skip_indexer(l, pos, g.rows) {
    g.project(a + "indexer.wq_b", "qa", "iq", 1280, 4096)
    g.run("index_rotate", 32, ["token", "iq"])
    if g.tp >= 0 && g.rows >= KEEP {
      g.run(
        "f16mv_mma32",
        1,
        ["in", a + "indexer.weights_proj.weight", "iw", "token"],
        reuse=32,
      )
    } else if g.rows > 1 {
      g.run(
        "f16mv_n",
        4,
        ["in", a + "indexer.weights_proj.weight", "iw", "token"],
        reuse=g.rows,
      )
    } else {
      g.run("f16mv", 4, ["in", a + "indexer.weights_proj.weight", "iw"])
    }
    let stages = if l > 20 && !direct { 2 } else { 1 }
    // The grid-stride scorer fills the SMs without an inactive second z plane.
    let blocks = if g.rows >= KEEP { 256 } else { 1024 }
    if g.rows <= 32 {
      g.run(
        "index_score",
        blocks,
        ["token", "iq", "iw", "keys\{src}", "list", "score"],
        slots=stages,
      )
      if l == 20 && !direct {
        g.run("block_max", 128, ["token", "score", "maxima"])
        g.run("pick_blocks", 1, ["token", "maxima", "list"])
      }
      g.run("pick_keys", 1, ["token", "score", "list", "sel"], slots=stages)
    } else if direct && g.rows >= KEEP && g.batch.second < 0 {
      // One score plane holds CHUNK * DIRECT_KEYS floats without increasing
      // scratch. Each CTA reuses the query across its grid-stride key loop.
      let rows = g.rows
      let tok = g.token
      for start = 0; start < rows; start = start + CHUNK {
        let s = start / 32
        g.rows = (rows - start).min(CHUNK)
        g.token = tok + "_s\{s}"
        g.run("index_score_direct", 16, [
          "token",
          "iq_s\{s}",
          "iw_s\{s}",
          "keys\{src}",
          "list_s\{s}",
          "score",
        ])
        g.run("pick_direct", 1, ["token", "score", "sel_s\{s}"])
      }
      g.token = tok
      g.rows = rows
    } else {
      let saved_rows = g.rows
      let saved_tok = g.token
      let stripes = (saved_rows + 31) / 32
      for s in 0..<stripes {
        g.rows = (saved_rows - s * 32).min(32)
        g.token = saved_tok + "_s\{s}"
        g.run(
          if saved_rows >= KEEP {
            "index_score_mma"
          } else {
            "index_score"
          },
          blocks,
          ["token", "iq_s\{s}", "iw_s\{s}", "keys\{src}", "list_s\{s}", "score"],
          slots=stages,
          back=g.batch.second >= 0 && s * 32 >= CHUNK,
        )
        if l == 20 && !direct {
          g.run("block_max", 128, ["token", "score", "maxima"])
          g.run("pick_blocks", 1, ["token", "maxima", "list_s\{s}"])
        }
        g.run(
          "pick_keys",
          1,
          ["token", "score", "list_s\{s}", "sel_s\{s}"],
          slots=stages,
        )
      }
      g.token = saved_tok
      g.rows = saved_rows
    }
  }
  if boundary is Some(key) && index_layer(l) {
    let stage = g.ctx.create_ordered_kernel_executor(
      g.stream,
      g.launches[:],
      policy=OrderedKernelCaptureRequired,
    )
    g.graphs["\{key}/index\{l}"] = stage
    g.launches.clear()
  }
  if g.tp >= 0 && g.rows == 6 {
    g.emit(
      "lf_prefetch_o",
      4,
      [g.shard, a + "wo_a", a + "wo_b", "link"],
      1,
      1,
      false,
    )
  }
  let tc_attn = g.tp >= 0 && g.rows >= KEEP
  let parts = g.dec.kv_parts(pos, g.rows)
  if g.tp >= 0 && !replay && parts > 1 {
    g.run("attend_decode_splitkv", 8 * parts, [
      "token", "q", window_arg, cache, "sel", "kv_split_buf",
    ])
    g.run(
      "attend_decode_splitkv_merge",
      8,
      ["token", a + "attn_sink", "kv_split_buf", "attention"],
      slots=parts,
    )
  } else if g.tp >= 0 &&
    !replay &&
    !tc_attn &&
    g.rows <= 6 &&
    g.dec.tc_decode_attn &&
    (g.dec.fp8_kv || !g.dec.short_idx_skip || pos + g.rows > 512) {
    if g.dec.fp8_kv {
      g.run(
        "attend_tc16_fused_fp8",
        2,
        [
          "token",
          "q",
          "window_fp8_\{slot}",
          "cache_fp8_\{src}",
          a + "attn_sink",
          "sel",
          "kv_split_buf",
          "attn_ticket",
          "attention",
        ],
        slots=4,
      )
    } else {
      g.run(
        "attend_tc16_fused",
        2,
        [
          "token",
          "q",
          window_arg,
          cache,
          a + "attn_sink",
          "sel",
          "kv_split_buf",
          "attn_ticket",
          "attention",
        ],
        slots=4,
      )
    }
  } else {
    g.run(
      if tc_attn && g.pf.resident_attention && g.batch.second < 0 {
        if replay {
          "attend_replay_resident"
        } else {
          "attend_resident"
        }
      } else if replay {
        "attend_replay_tc32"
      } else if tc_attn {
        "attend_tc32"
      } else if g.tp >= 0 && g.rows <= 6 {
        "attend_decode_quad"
      } else {
        "attend"
      },
      if replay || tc_attn {
        1
      } else if g.tp >= 0 && g.rows <= 6 {
        8
      } else {
        64
      },
      ["token", "q", window_arg, cache, a + "attn_sink", "sel", "attention"],
    )
  }
  if wide {
    g.emit("window_end", 1, ["token", "linear_kv", win], 1024, 1, false)
    if g.dec.fp8_kv {
      g.emit(
        "window_end_fp8",
        1,
        ["token", win, "window_fp8_\{slot}"],
        1024,
        1,
        false,
      )
    }
  }
  g.project(a + "wo_a", "attention", "oa", 4096, 1024, slots=8)
  g.project(a + "wo_b", "oa", "out", 8192, 5120)
  if g.tp < 0 {
    g.run("scatter", 20, ["x", "mix", "out"])
  }
}

///|
fn GPU::experts(g : GPU, p : String, next_norm~ : String? = None) -> Unit raise {
  let f = p + "ffn."
  g.branch(p, "ffn")
  // Keep the logits in FP32 through selection. Rounding a near tie to
  // BF16 before adding the correction bias changes the expert set.
  if g.tp >= 0 && g.rows >= KEEP {
    g.run(
      "f16mv_router_mma32",
      6,
      ["in", f + "gate.weight", "router", "token"],
      reuse=32,
    )
  } else if g.tp >= 0 && g.rows <= 6 {
    g.run(
      "f16mv_router_96",
      96,
      ["in", f + "gate.weight", "router", "token"],
      reuse=g.rows,
    )
  } else {
    g.run(
      "f16mv_router_n",
      48,
      ["in", f + "gate.weight", "router", "token"],
      reuse=g.rows,
    )
  }
  let tile = g.pf.expert_tile(g.rows, g.batch.second >= 0)
  if g.tp >= 0 && g.rows == 6 && g.dec.prefetch_f {
    g.emit("lf_prefetch_f_sh", 3, [g.shard, f], 1, 1, false)
  }
  if g.tp >= 0 && g.rows <= 6 && g.dec.fused_router_group {
    g.run(
      "select6_group",
      1,
      [
        "router",
        f + "gate.bias",
        "ids",
        "prob",
        f + "gate.bias_vl",
        "u_eid",
        "u_count",
        "u_slots",
        "token",
      ],
      reuse=g.rows,
    )
  } else {
    g.route_experts(f, tile)
  }
  if g.tp >= 0 && g.rows <= 6 && (g.dec.fused_gate_up || g.dec.fused_down) {
    g.decode_experts(f)
    return
  }
  if g.tp >= 0 && g.rows <= 6 {
    let saved = g.rows
    g.run(
      "transform_h",
      5120 / 128,
      [g.shard, f, "ids", "in", "hx", "token"],
      slots=14,
    )
    let rhb = g.bits.get(f).unwrap_or(6)
    let fused = saved == 6 && (rhb == 5 || rhb == 6)
    if fused {
      g.emit(
        "gate_split4_\{rhb}",
        9,
        [
          g.shard,
          f,
          "u_eid",
          "u_count",
          "u_slots",
          "hx",
          "split",
          "shared_split",
          "link",
          "gate_ticket",
          "gate_down",
        ],
        160,
        2,
        false,
      )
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
    }
    let down_input = if fused { "gate_down" } else { "hx" }
    if saved == 6 && g.dec.fused_down_epilogue {
      g.emit(
        "down_fused_hb\{rhb}",
        40,
        [
          g.shard,
          f,
          "u_eid",
          "u_count",
          "u_slots",
          down_input,
          "partial",
          "split",
          "prob",
          "down_ticket",
          "oa_sum",
          "link",
        ],
        40,
        1,
        false,
      )
      g.rows = saved
    } else {
      g.rows = saved * 6
      g.run(
        "mat_moe_hb\{rhb}",
        40,
        [
          g.shard,
          f,
          "u_eid",
          "u_count",
          "u_slots",
          down_input,
          "partial",
          "link",
        ],
        slots=1,
      )
      g.rows = 4
      g.run(
        "mat_shared_\{saved}_hb10",
        40,
        [g.shard, f, down_input, "split", "link"],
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
    if saved == 6 && g.layer_id < 39 {
      let next = g.layer_id + 1
      let a = "layers.\{next}.attn."
      g.emit(
        "lf_prefetch_x",
        3,
        [
          "shard\{next}",
          a + "wq_a",
          a + "wkv",
          a + "wq_b",
          "link",
          "qb_lane\{next}",
        ],
        1,
        1,
        false,
      )
    }
    g.exchange_scatter(
      "oa_sum",
      None,
      prepacked=saved == 6 && g.dec.fused_down_epilogue,
      next_norm~,
    )
    return
  }
  if g.tp >= 0 && g.rows >= 7 {
    let saved = g.rows
    let rhb = g.bits.get(f).unwrap_or(6)
    let sh_sym = if saved >= 17 {
      "mat_shared_prefill32_hb10"
    } else {
      "mat_shared_prefill_hb10"
    }
    let sh_blks = if saved >= 17 { (saved + 31) / 32 } else { (saved + 7) / 8 }
    let moe_e4 = g.pf.fp8 && saved >= KEEP
    let sh_packed = g.pf.pack && saved >= KEEP && g.batch.second < 0
    let moe_jobs = (saved * 6).min(384 + saved * 6 / tile)
    if moe_e4 && sh_packed {
      let routed = expert_project_symbol(tile, rhb)
      // Four warps pack the twelve Gate/Up inputs into paired K32 fragments.
      g.run("transform_e4_moe", 5120 / 128, [g.shard, f, "ids", "in", "hx"])
      g.rows = moe_jobs
      g.run(
        routed,
        9,
        [g.shard, f, "u_eid", "u_count", "u_slots", "hx", "gu", "link"],
        slots=2,
      )
      g.rows = saved
      g.run(
        "transform_e4_sh_gu",
        5120 / 128,
        [g.shard, f, "in", "x_e4"],
        slots=2,
      )
      g.run(
        "prefill_gemm_sh",
        9,
        [g.shard, f, "e4/" + f + "sh_gu", "x_e4", "gu", "link", "token"],
        slots=2,
        reuse=128,
      )
      g.rows = saved
      // Fused SwiGLU + WHT + FP8 for both 6 routed slots (hx) and shared slot 6 (x_e4).
      g.run(
        "swiglu_transform_e4",
        9,
        [g.shard, f, "ids", "gu", "hx", "x_e4", "link"],
        slots=2, // Four independent slots per block, last warp inactive.
      )
      g.rows = moe_jobs
      g.run(
        routed,
        40,
        [g.shard, f, "u_eid", "u_count", "u_slots", "hx", "partial", "link"],
        slots=1,
      )
      g.rows = saved
      g.run(
        "prefill_gemm_sh",
        40,
        [g.shard, f, "e4/" + f + "sh_down", "x_e4", "partial", "link", "token"],
        slots=1,
        reuse=128,
      )
      g.rows = saved
      g.reduce_scatter(None)
      return
    }
    g.run(
      "transform_h",
      5120 / 128,
      [g.shard, f, "ids", "in", "hx", "token"],
      slots=14,
    )
    g.rows = moe_jobs
    g.run(
      "mat_moe_prefill_hb\{rhb}",
      9,
      [g.shard, f, "u_eid", "u_count", "u_slots", "hx", "gu", "link"],
      slots=2,
    )
    if sh_packed {
      g.rows = saved
      g.run(
        "transform_e4_sh_gu",
        5120 / 128,
        [g.shard, f, "in", "x_e4"],
        slots=2,
      )
      g.run(
        "prefill_gemm_sh",
        9,
        [g.shard, f, "e4/" + f + "sh_gu", "x_e4", "gu", "link", "token"],
        slots=2,
        reuse=128,
      )
    } else {
      g.rows = sh_blks
      g.run(sh_sym, 9, [g.shard, f, "hx", "gu", "link"], slots=2)
    }
    g.rows = saved
    g.run(
      "swiglu_transform_h",
      9,
      [g.shard, f, "ids", "gu", "hx", "token"],
      slots=7,
    )
    g.rows = moe_jobs
    g.run(
      "mat_moe_prefill_hb\{rhb}",
      40,
      [g.shard, f, "u_eid", "u_count", "u_slots", "hx", "partial", "link"],
      slots=1,
    )
    if sh_packed {
      g.rows = saved
      g.run("pack_hx_e4_sh_down", 9, ["hx", "x_e4"])
      g.run(
        "prefill_gemm_sh",
        40,
        [g.shard, f, "e4/" + f + "sh_down", "x_e4", "partial", "link", "token"],
        slots=1,
        reuse=128,
      )
    } else {
      g.rows = sh_blks
      g.run(sh_sym, 40, [g.shard, f, "hx", "partial", "link"], slots=1)
    }
    g.rows = saved
    g.run("combine_tp", 20, ["partial", "prob", "oa_sum"])
    g.exchange_scatter(
      "oa_sum",
      None,
      prepacked=saved == 6 && g.dec.fused_down_epilogue,
      next_norm~,
    )
    return
  }
  g.project(f, "in", "gu", 5120, 2304, slots=14)
  g.run("swiglu", 9, ["gu", "act", "token"], slots=7)
  if g.tp >= 0 {
    g.project(f, "act", "partial", 1152, 5120, slots=7)
    g.run("combine_tp", 20, ["partial", "prob", "oa_sum"])
    g.exchange_scatter("oa_sum", None)
  } else {
    g.project(f, "act", "partial", 2304, 5120, slots=7)
    g.run("combine", 20, ["partial", "prob", "out", "token"])
    g.run("scatter", 20, ["x", "mix", "out"])
  }
}
