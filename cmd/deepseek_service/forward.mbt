///|
/// The three trailing zero ratios in the 1214 checkpoint belong to the
/// draft layers 40..42. Capturing backbone layers 37..39 for DSpark does
/// not remove their access to the compressed keys from layer 20.
fn attention_metadata(layer : Int32) -> String {
  if layer < 2 || layer >= 40 {
    "token0"
  } else if layer < 20 {
    "token2"
  } else {
    "token1"
  }
}

///|
fn index_layer(l : Int32) -> Bool {
  l == 2 || l == 8 || l == 14 || (l >= 20 && l <= 36 && l % 4 == 0)
}

///|
fn GPU::project(
  g : GPU,
  w : String,
  x : String,
  y : String,
  k : Int32,
  n : Int32,
  slots~ : Int32 = 1,
) -> Unit raise {
  let group = if g.tp >= 0 && g.rows >= 17 && (slots == 1 || slots == 8) {
    32
  } else if g.tp >= 0 && g.rows >= 7 && (slots == 1 || slots == 8) {
    8
  } else if g.tp < 0 && g.rows == CHUNK && (slots == 1 || slots == 8) {
    4
  } else {
    1
  }
  g.run(
    if g.tp >= 0 {
      "transform_h"
    } else {
      "transform"
    },
    k / 128,
    [g.shard, w, "ids", x, "hx", "token"],
    slots~,
  )
  if g.split_k && g.rows <= 6 && n != 129280 {
    let width = if slots == 14 || n == 32768 { n / 2 } else { n }
    let parts = if slots == 8 || (slots == 1 && n <= 5120) { 16 } else { 4 }
    let reuse = if g.rows >= 2 && g.rows <= 6 && (slots == 1 || slots == 8) {
      g.rows
    } else {
      1
    }
    let sym = if slots == 1 || slots == 8 {
      let hb = g.bits.get(w).unwrap_or(10)
      "mat_split_\{reuse}_hb\{hb}"
    } else {
      "mat_split"
    }
    g.rows *= parts
    g.run(
      sym,
      if slots == 1 || slots == 8 {
        width / 128
      } else {
        (width + 255) / 256
      },
      [g.shard, w, "ids", "hx", "split", "link"],
      slots~,
      reuse~,
    )
    g.rows /= parts
    g.run(
      "mat_merge",
      width / 128,
      [g.shard, w, "ids", "split", if k == 8192 { "oa_sum" } else { y }, "link"],
      slots~,
    )
    if k == 8192 {
      g.exchange("tp_sum", "oa_sum")
      g.run("mat_finish_scatter", 40, [g.shard, w, "oa_sum", "x", "mix"])
    }
    return
  }
  if g.tp >= 0 && k == 8192 {
    let hb = g.bits.get(w).unwrap_or(10)
    let wo = if group == 32 {
      "mat_wo32_hb\{hb}"
    } else if group == 8 {
      "mat_wo8_hb\{hb}"
    } else {
      "mat_wo"
    }
    g.run(
      wo,
      if group >= 8 {
        40
      } else {
        20
      },
      [g.shard, w, "hx", "oa_sum", "link"],
      reuse=group,
    )
    g.exchange("tp_sum", "oa_sum")
    g.run("mat_finish_scatter", 40, [g.shard, w, "oa_sum", "x", "mix"])
    return
  }
  if g.tp >= 0 && (slots > 1 || n == 32768) {
    let is_mma = group >= 8
    let hb = g.bits.get(w).unwrap_or(10)
    g.run(
      if group == 1 {
        "mat_tp"
      } else if group == 32 {
        "mat_tp_32_hb\{hb}"
      } else if group == 8 {
        "mat_tp_eight"
      } else {
        "mat_tp_four"
      },
      if slots == 8 || slots == 7 {
        if is_mma {
          n / 128
        } else {
          n / 256
        }
      } else if is_mma {
        n / 2 / 128
      } else {
        (n / 2 + 255) / 256
      },
      [g.shard, w, "ids", "hx", y, "link"],
      slots~,
      reuse=group,
    )
    return
  }
  let head_reuse = if g.rows >= 2 && g.rows <= 6 && slots == 1 {
    g.rows
  } else {
    group
  }
  let is_mma_s = g.tp >= 0 && group >= 8
  let hb = g.bits.get(w).unwrap_or(10)
  let head_sym = if head_reuse == 1 {
    "mat_single"
  } else if is_mma_s && group == 32 {
    "mat_32_hb\{hb}"
  } else if is_mma_s {
    "mat_eight"
  } else if group == 4 && g.rows == CHUNK {
    "mat_four"
  } else {
    "mat_single_\{head_reuse}"
  }
  g.run(
    head_sym,
    if is_mma_s {
      n / 128
    } else {
      n / 256
    },
    [g.shard, w, "ids", "hx", y],
    slots~,
    reuse=head_reuse,
  )
}

///|
fn GPU::exchange(g : GPU, symbol : String, key : String) -> Unit raise {
  if g.tp >= 0 {
    if symbol == "tp_sum" && g.rows > 6 {
      let saved = g.rows
      let packed = saved == PACKED_ROWS
      let height = if packed { CHUNK } else { saved }
      let meta = if packed { "half_rows" } else { "token" }
      let stripes = (height + 101) / 102
      for part in 0..<(if packed { 2 } else { 1 }) {
        for s in 0..<stripes {
          let n = (height - s * 102).min(102)
          g.rows = n
          g.run("tp_sum_pack_\{s}", 10, ["link", meta, key], back=part == 1)
          g.rows = 1
          g.run("tp_sum_xchg_\{s}", 1, ["link", meta])
          g.rows = n
          g.run("tp_sum_add_\{s}", 10, ["link", meta, key], back=part == 1)
        }
      }
      g.rows = saved
    } else {
      g.run(symbol, 1, ["link", "token", key], reuse=g.rows)
    }
  }
}

///|
fn GPU::branch(g : GPU, p : String, which : String) -> Unit raise {
  let key = p + "hc_" + which
  g.run("collapse", 1, ["x", "mix", p + which + "_norm.weight", "in"])
  if g.tp >= 0 && g.rows >= 128 {
    g.run("mix_logits_mma16", 1, ["x", key + "_fn", "mix", "token"], reuse=16)
  } else if g.tp >= 0 || g.rows > 1 {
    g.run("mix_logits_n", 25, ["x", key + "_fn", "mix", "token"], reuse=g.rows)
  } else {
    g.run("mix_logits", 25, ["x", key + "_fn", "mix"])
  }
  g.run("mix", 1, [key + "_base", key + "_scale", "mix"])
}

///|
fn GPU::attention(
  g : GPU,
  l : Int32,
  p : String,
  sparse : Bool,
  direct : Bool,
  boundary : String?,
) -> Unit raise {
  g.branch(p, "attn")
  let a = p + "attn."
  g.project(a + "wq_a", "in", "qa", 5120, 1280)
  g.run("q_norm", 1, ["qa", a + "q_norm.weight"])
  g.project(a + "wq_b", "qa", "q", 1280, 32768)
  g.project(a + "wkv", "in", "kv", 5120, 512)
  let slot = if g.tp >= 0 { l } else { l % 20 }
  let win = "window\{slot}"
  g.run("save_kv", 1, ["token", "kv", a + "kv_norm.weight", win])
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
  if l == src {
    let c = a + "compressor."
    if g.tp >= 0 && g.rows >= 128 {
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
      if g.tp >= 0 && g.rows >= 128 {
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
    // Populate the key index even while every row fits in the shortlist.
    if g.tp >= 0 && g.rows >= 128 {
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
  if sparse && index_layer(l) {
    g.project(a + "indexer.wq_b", "qa", "iq", 1280, 4096)
    g.run("index_rotate", 32, ["token", "iq"])
    if g.tp >= 0 && g.rows >= 128 {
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
    // index_score uses a grid-stride loop. Keep full occupancy across
    // prefill stripes without launching the inactive second z plane.
    let blocks = if direct && g.rows >= 128 { 256 } else { 1024 }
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
    } else {
      let saved_rows = g.rows
      let saved_tok = g.token
      let stripes = (saved_rows + 31) / 32
      for s in 0..<stripes {
        g.rows = (saved_rows - s * 32).min(32)
        g.token = saved_tok + "_s\{s}"
        g.run(
          if direct && g.rows == 32 && saved_rows >= 128 {
            "index_score_four"
          } else {
            "index_score"
          },
          blocks,
          ["token", "iq_s\{s}", "iw_s\{s}", "keys\{src}", "list_s\{s}", "score"],
          slots=stages,
          back=s * 32 >= CHUNK,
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
  let paired = g.tp >= 0 && g.rows >= 128
  g.run(
    if paired {
      "attend_prefill_pair"
    } else {
      "attend"
    },
    if paired {
      16
    } else {
      64
    },
    ["token", "q", win, cache, a + "attn_sink", "sel", "attention"],
  )
  g.project(a + "wo_a", "attention", "oa", 4096, 1024, slots=8)
  g.project(a + "wo_b", "oa", "out", 8192, 5120)
  if g.tp < 0 {
    g.run("scatter", 20, ["x", "mix", "out"])
  }
}

///|
fn GPU::experts(g : GPU, p : String) -> Unit raise {
  g.branch(p, "ffn")
  let f = p + "ffn."
  // Keep the logits in FP32 through selection. Rounding a near tie to
  // BF16 before adding the correction bias changes the expert set.
  if g.tp >= 0 && g.rows >= 128 {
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
  g.run("select6", 1, [
    "router",
    f + "gate.bias",
    "ids",
    "prob",
    f + "gate.bias_vl",
    "token",
  ])
  if g.tp >= 0 {
    g.run(
      if g.rows <= 6 {
        "group_experts"
      } else {
        "group_experts_prefill"
      },
      1,
      ["ids", "u_eid", "u_count", "u_slots", "token"],
      reuse=g.rows,
    )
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
    g.rows = saved * 6
    g.run(
      "mat_moe_hb\{rhb}",
      40,
      [g.shard, f, "u_eid", "u_count", "u_slots", "hx", "partial", "link"],
      slots=1,
    )
    g.rows = 4
    g.run(
      "mat_shared_\{saved}_hb10",
      40,
      [g.shard, f, "hx", "split", "link"],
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
    g.exchange("tp_sum", "oa_sum")
    g.run("scatter_f32", 20, ["x", "mix", "oa_sum"])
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
    let moe_jobs = (saved * 6).min(384 + saved * 6 / 32)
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
    g.rows = sh_blks
    g.run(sh_sym, 9, [g.shard, f, "hx", "gu", "link"], slots=2)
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
    g.rows = sh_blks
    g.run(sh_sym, 40, [g.shard, f, "hx", "partial", "link"], slots=1)
    g.rows = saved
    g.run("combine_tp", 20, ["partial", "prob", "oa_sum"])
    g.exchange("tp_sum", "oa_sum")
    g.run("scatter_f32", 20, ["x", "mix", "oa_sum"])
    return
  }
  g.project(f, "in", "gu", 5120, 2304, slots=14)
  g.run("swiglu", 9, ["gu", "act", "token"], slots=7)
  if g.tp >= 0 {
    g.project(f, "act", "partial", 1152, 5120, slots=7)
    g.run("combine_tp", 20, ["partial", "prob", "oa_sum"])
    g.exchange("tp_sum", "oa_sum")
    g.run("scatter_f32", 20, ["x", "mix", "oa_sum"])
  } else {
    g.project(f, "act", "partial", 2304, 5120, slots=7)
    g.run("combine", 20, ["partial", "prob", "out", "token"])
    g.run("scatter", 20, ["x", "mix", "out"])
  }
}

///|
fn GPU::plan(
  g : GPU,
  rank : Int32,
  rows : Int32,
  sparse : Bool,
  head : Bool,
  fault : Bool,
  pos : Int32,
) -> @device.OrderedKernelExecutor raise {
  let is_dyn = rows >= 7 &&
    rows != CHUNK &&
    rows != 128 &&
    rows != 32 &&
    rows != 8
  let tag = if is_dyn { "dyn:" } else { "" }
  let direct = rows == PACKED_ROWS || pos + rows <= DIRECT_KEYS
  let key = "\{tag}\{direct}/\{g.lane}/\{g.batch.second}/\{rows}/\{sparse}/\{head}/\{g.large[g.lane]}/\{fault}"
  if g.graphs.get(key) is Some(q) {
    if fault {
      g.run_shortlists(key, rows, pos)
    }
    return q
  }
  if is_dyn {
    let dyn_keys : Array[String] = []
    for k, _ in g.graphs {
      if k.has_prefix("dyn:") {
        dyn_keys.push(k)
      }
    }
    if dyn_keys.length() >= 16 {
      let victim = dyn_keys[0]
      if g.graphs.get(victim) is Some(old) {
        old.close() catch {
          _ => ()
        }
      }
      g.graphs.remove(victim)
    }
  }
  g.launches.clear()
  g.rows = rows
  for
    l in (if g.tp >= 0 { 0 } else { rank * 20 })..<(if g.tp >= 0 {
      40
    } else {
      rank * 20 + 20
    }) {
    g.token = attention_metadata(l)
    g.shard = "shard\{l}"
    let p = "layers.\{l}."
    if l == 0 {
      g.run("embed", 80, ["token", "embed.weight", "x", "mix", "visual"])
    }
    if l == 1 || l == 14 {
      g.exchange("tp_eng", "eng\{l}")
      let en = p + "engram."
      if g.tp >= 0 {
        if g.rows >= 128 {
          g.run(
            "f16mv_tp_eng_mma32",
            200,
            ["eng\{l}", en + "wkv.weight", "eng_out", "link", "token"],
            reuse=32,
          )
        } else {
          g.run(
            "f16mv_tp_eng",
            1600,
            ["eng\{l}", en + "wkv.weight", "eng_out", "link", "token"],
            reuse=g.rows,
          )
        }
        g.exchange("tp_eng_out", "eng_out")
      } else {
        g.run("f16mv", 3200, ["eng\{l}", en + "wkv.weight", "eng_out"])
      }
      g.run("engram", 4, [
        "x",
        "eng_out",
        en + "q_weight",
        en + "k_weight",
        "token",
      ])
    }
    g.attention(l, p, sparse, direct, if fault { Some(key) } else { None })
    g.experts(p)
    if g.tp >= 0 && l >= 37 {
      g.run("capture_mean_\{l - 37}", 20, ["x", "cap"])
    }
  }
  if g.tp >= 0 {
    g.shard = "shard39"
    g.run("transform_h", 15360 / 128, [
      "shard39", "mtp.0.main_proj", "ids", "cap", "mtp_hx", "token",
    ])
    let main_rows = if rows >= 17 { 32 } else if rows >= 7 { 8 } else { rows }
    g.run(
      "mat_main_proj_\{main_rows}",
      40,
      ["shard39", "mtp.0.main_proj", "mtp_hx", "mtp_main"],
      reuse=main_rows,
    )
    g.run("rms_norm_h", 1, ["mtp_main", "mtp.0.main_norm.weight"])
    for m in 0..<3 {
      g.shard = if m == 0 { "shard39" } else { "shard40" }
      g.project("mtp.\{m}.attn.wkv", "mtp_main", "kv", 5120, 512)
      g.run("mtp_save_kv", 1, [
        "token",
        "kv",
        "mtp.\{m}.attn.kv_norm.weight",
        "mtp_ring\{m}",
      ])
    }
    g.shard = "shard39"
  }
  if head {
    let head_rows = if g.tp >= 0 && rows <= 6 { rows } else { 1 }
    if g.tp >= 0 && rows <= 6 {
      g.run("collapse", 1, ["x", "mix", "norm.weight", "in"])
    } else {
      g.rows = 1
      g.run("collapse", 1, ["x\{rows}", "mix\{rows}", "norm.weight", "in"])
    }
    if g.tp >= 0 {
      g.run("transform_h", 5120 / 128, [
        g.shard,
        "head",
        "ids",
        "in",
        "hx",
        "token",
      ])
      g.run(
        "mat_head_tp_\{head_rows}",
        64640 / 128,
        [g.shard, "head", "hx", "head_out", "link"],
        reuse=head_rows,
      )
      g.run("argmax_tp", 1, ["head_out", "best_val", "chosen", "link"])
      g.run(
        "tp_argmax",
        1,
        ["link", "token", "best_val", "chosen"],
        reuse=g.rows,
      )
    } else {
      g.project("head", "in", "head_out", 5120, 129280)
      g.run("argmax", 1, ["head_out", "chosen"])
    }
  }
  let q = g.ctx.create_ordered_kernel_executor(
    g.stream,
    g.launches[:],
    policy=OrderedKernelCaptureRequired,
  )
  g.graphs[key] = q
  g.launches.clear()
  if fault {
    g.run_shortlists(key, rows, pos)
  }
  q
}

///|
/// The same AOT operations and reductions run in order. Only a nonresident
/// long decode pauses at index boundaries to gather missing value pages.
fn GPU::run_shortlists(
  g : GPU,
  key : String,
  rows : Int32,
  pos : Int32,
) -> Unit raise {
  let pool = g.tier.unwrap()
  for l in [2, 8, 14, 20, 24, 28, 32, 36] {
    let stage = g.graphs["\{key}/index\{l}"]
    stage.launch_captured()
    stage.record_completion()
    finish(stage)
    let ids = g.buffers["sel"].copy_to_host(0L, (rows * 2048).to_int64())
    let plane = if l >= 20 { 3 } else { (l - 2) / 6 }
    pool.selected(plane, ids, rows, pos, if l >= 20 { 1 } else { 2 })
  }
}

///|
fn valid_chunk(pos : Int32, rows : Int32) -> Bool {
  (rows == 1 || (rows == CHUNK && pos % 2 == 0)) &&
  pos >= 0 &&
  pos <= CAPACITY - rows
}

///|
fn GPU::submit(
  g : GPU,
  rank : Int32,
  ids : Array[Int32],
  pos : Int32,
  head : Bool,
) -> @device.OrderedKernelExecutor raise {
  let rows = ids.length()
  let packed = g.batch.second >= 0
  guard (if packed {
    rows == PACKED_ROWS &&
    !head &&
    g.tp >= 0 &&
    pos + CHUNK <= DIRECT_KEYS &&
    g.batch.offset + CHUNK <= DIRECT_KEYS
  } else {
    valid_chunk(pos, rows) || (g.tp >= 0 && valid_tp(pos, rows))
  }) else {
    fail("invalid chunk")
  }
  for
    ratio in (if g.tp >= 0 {
      [0, 1, 2]
    } else {
      [0, if rank == 0 { 2 } else { 1 }]
    }) {
    let b = @buffer.Buffer()
    for j, id in ids {
      guard id >= 0 && id <= VISUAL_ROW else { fail("invalid token") }
      b.write_int_le(id | ((g.tp + 1) << 20))
      b.write_int_le(
        if packed && j >= CHUNK {
          g.batch.offset + j - CHUNK
        } else {
          pos + j
        },
      )
      b.write_int_le(ratio)
      b.write_int_le(rows)
    }
    g.put("token\{ratio}", b.to_bytes())
  }
  let count = if packed { CHUNK } else { rows }
  let last = if packed { pos.max(g.batch.offset) } else { pos }
  let need_index = (last + count) / (if g.tp < 0 && rank == 0 { 2 } else { 1 }) >
    512
  let fault = g.large[g.lane] && g.tier.unwrap().prepare(g.lane, pos, count)
  let q = g.plan(rank, rows, need_index, head, fault, pos)
  q.launch_captured()
  q.record_completion()
  q
}

///|
fn GPU::dspark_plan(g : GPU) -> @device.OrderedKernelExecutor raise {
  let key = "dspark/\{g.lane}"
  if g.graphs.get(key) is Some(q) {
    return q
  }
  g.launches.clear()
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
    g.run("mtp_attend", 64, [
      "token",
      "q",
      "mtp_ring\{m}",
      "mtp_dkv",
      a + "attn_sink",
      "attention",
    ])
    g.project(a + "wo_a", "attention", "oa", 4096, 1024, slots=8)
    g.project(a + "wo_b", "oa", "out", 8192, 5120)
    g.branch(p, "ffn")
    g.run("f16mv_mtp_gate", 16, ["in", f + "gate.weight", "router"])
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
    g.rows = 15
    g.run(
      "mat_moe_hb8",
      40,
      [g.shard, f, "u_eid", "u_count", "u_slots", "hx", "partial", "link"],
      slots=1,
    )
    g.rows = 4
    g.run("mat_shared_5_hb8", 40, [g.shard, f, "hx", "split", "link"], slots=1)
    g.rows = 5
    g.run("combine_tp_shared", 40, [
      g.shard,
      f,
      "split",
      "partial",
      "prob",
      "oa_sum",
    ])
    g.exchange("tp_sum", "oa_sum")
    g.run("scatter_f32", 20, ["x", "mix", "oa_sum"])
  }
  g.shard = "shard39"
  g.run("collapse", 1, ["x", "mix", "mtp.2.norm.weight", "in"])
  g.run("transform_h", 5120 / 128, [
    "shard39", "head", "ids", "in", "hx", "token",
  ])
  g.run(
    "mat_head_tp_5",
    64640 / 128,
    ["shard39", "head", "hx", "head_out", "link"],
    reuse=5,
  )
  for r in 0..<5 {
    g.run(
      "markov_bias_\{r}",
      (64640 + 255) / 256,
      [
        "mtp_ids", "mtp.2.markov_head.markov_w1.weight", "mtp.2.markov_head.markov_w2.weight",
        "head_out",
      ],
      reuse=5,
    )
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

///|
fn finish(q : @device.OrderedKernelExecutor) -> Unit raise {
  q.wait_completion()
  q.reset()
}
