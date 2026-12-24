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
fn GPU::exchange(g : GPU, symbol : String, key : String) -> Unit raise {
  if g.tp >= 0 {
    if symbol == "tp_sum" && g.rows > 6 {
      let saved = g.rows
      let packed = saved > CHUNK
      let chunk_span = if packed { CHUNK } else { saved }
      let parts = if packed { (saved + CHUNK - 1) / CHUNK } else { 1 }
      let meta = if packed { "half_rows" } else { "token" }
      let bf16 = g.pf.fp8 && saved >= KEEP
      let stripe_rows = if bf16 { 512 } else { 102 }
      for part in 0..<parts {
        let height = if packed {
          (saved - part * CHUNK).min(CHUNK)
        } else {
          chunk_span
        }
        let plane = if packed && g.pf.width > PACKED_ROWS {
          "stripe\{part}"
        } else {
          key
        }
        let stripes = (height + stripe_rows - 1) / stripe_rows
        for s in 0..<stripes {
          let n = (height - s * stripe_rows).min(stripe_rows)
          g.rows = n
          if bf16 {
            g.run(
              "tp_sum_bf16_pack_\{s}",
              5,
              ["link", meta, plane],
              back=saved == PACKED_ROWS && part == 1,
            )
            g.rows = 1
            g.run("tp_sum_bf16_xchg_\{s}", 1, ["link", meta])
            g.rows = n
            g.run(
              "tp_sum_bf16_add_\{s}",
              5,
              ["link", meta, plane],
              back=saved == PACKED_ROWS && part == 1,
            )
          } else {
            g.run(
              "tp_sum_pack_\{s}",
              10,
              ["link", meta, plane],
              back=saved == PACKED_ROWS && part == 1,
            )
            g.rows = 1
            g.run("tp_sum_xchg_\{s}", 1, ["link", meta])
            g.rows = n
            g.run(
              "tp_sum_add_\{s}",
              10,
              ["link", meta, plane],
              back=saved == PACKED_ROWS && part == 1,
            )
          }
        }
      }
      g.rows = saved
    } else if g.rows >= KEEP && (symbol == "tp_eng" || symbol == "tp_eng_out") {
      // Pack and receive in parallel. Only the exchange publishes to RoCE.
      let step = eng_span(key)
      for start = 0; start < g.rows; start = start + step {
        let n = step.min(g.rows - start)
        let args = ["link", "\{key}/\{start}"]
        g.emit(symbol + "_pack", 1, args, n, 1, false)
        g.emit(symbol + "_exchange", 1, ["link"], n, 1, false)
        g.emit(symbol + "_receive", 1, args, n, 1, false)
      }
    } else if symbol == "tp_sum" {
      // Multi-CTA parallel pack + saved-slot RoCE publisher + parallel FP32 add for decode (1..6 rows).
      // Projection only reads x. Its consumer is the scatter after the exchange.
      let overlap = g.deferred_mix
      if overlap is Some(mix) {
        g.deferred_mix = None
        g.emit(
          "lf_overlap_mix",
          160,
          [
            "x",
            "bf16/" + mix + "_fn",
            mix + "_base",
            mix + "_scale",
            "mix_parts",
            "mix_counter",
            "mix",
          ],
          1,
          1,
          false,
        )
      }
      g.run("tp_sum_pack_0", 10, ["link", "token", key])
      g.emit("tp_publish_f32", 1, ["link", "tp_rx"], g.rows, 1, false)
      g.run("tp_sum_dec_add", 10, ["tp_rx", key])
      if overlap is Some(_) {
        g.emit("lf_join_mix", 1, ["token"], 1, 1, false)
      }
    } else {
      g.run(symbol, 1, ["link", "token", key], reuse=g.rows)
    }
  }
}

///|
/// Fused FP32 decode all-reduce + HC scatter (overlap-safe with lf_overlap_mix;
/// eliminates 86 launches/step + 10.5 MB/step oa_sum reload, 100% FP32 exact).
fn GPU::exchange_scatter(
  g : GPU,
  key : String,
  weight : String?,
  prepacked~ : Bool = false,
  next_norm~ : String? = None,
) -> Unit raise {
  if g.tp >= 0 && g.rows <= 6 && g.dec.fused_tp_scatter {
    let overlap = g.deferred_mix
    if overlap is Some(mix) {
      g.deferred_mix = None
      g.emit(
        "lf_overlap_mix",
        160,
        [
          "x",
          "bf16/" + mix + "_fn",
          mix + "_base",
          mix + "_scale",
          "mix_parts",
          "mix_counter",
          "mix",
        ],
        1,
        1,
        false,
      )
    }
    if !prepacked {
      g.run("tp_sum_pack_0", 10, ["link", "token", key])
    }
    g.emit("tp_publish_f32", 1, ["link", "tp_rx"], g.rows, 1, false)
    if overlap is Some(_) {
      g.emit("lf_join_mix", 1, ["token"], 1, 1, false)
    }
    match (weight, next_norm) {
      (Some(w), Some(norm)) => {
        g.run("tp_sum_dec_finish_scatter_collapse", 40, [
          g.shard,
          w,
          "tp_rx",
          key,
          "x",
          "mix",
          norm,
          "in",
          "scatter_rms",
          "scatter_ticket",
        ])
        g.collapsed_next = true
      }
      (Some(w), None) =>
        g.run("tp_sum_dec_finish_scatter", 40, [
          g.shard,
          w,
          "tp_rx",
          key,
          "x",
          "mix",
        ])
      (None, Some(norm)) => {
        g.run("tp_sum_dec_scatter_collapse", 20, [
          "tp_rx", key, "x", "mix", norm, "in", "scatter_rms", "scatter_ticket",
        ])
        g.collapsed_next = true
      }
      (None, None) =>
        g.run("tp_sum_dec_scatter", 20, ["tp_rx", key, "x", "mix"])
    }
  } else {
    g.exchange("tp_sum", key)
    match weight {
      Some(w) => g.run("mat_finish_scatter", 40, [g.shard, w, key, "x", "mix"])
      None => g.run("scatter_f32", 20, ["x", "mix", key])
    }
  }
}

///|
fn GPU::branch(g : GPU, p : String, which : String) -> Unit raise {
  let key = p + "hc_" + which
  if g.collapsed_next {
    g.collapsed_next = false
  } else {
    g.run("collapse", 1, ["x", "mix", p + which + "_norm.weight", "in"])
  }
  let packed = "bf16/" + key + "_fn"
  if g.tp >= 0 && g.rows >= KEEP {
    if g.pf.dense_tiles && g.regions.get(packed) is Some(_) {
      g.run("mix_bf16_mma16", 1, ["x", packed, "mix", "token"], reuse=16)
    } else {
      g.run("mix_logits_mma16", 1, ["x", key + "_fn", "mix", "token"], reuse=16)
    }
    g.run("mix", 1, [key + "_base", key + "_scale", "mix"])
  } else if g.tp >= 0 &&
    g.rows <= 6 &&
    g.pf.dense_tiles &&
    g.regions.get(packed) is Some(_) {
    if g.rows == 5 || g.rows == 6 {
      guard g.deferred_mix is None else { fail("unjoined coefficient branch") }
      g.deferred_mix = Some(key)
      return
    }
    g.emit(
      "mix_bf16_dec_split16",
      3,
      ["x", packed, "mix_tmp", "token"],
      16,
      1,
      false,
    )
    g.run("mix_split16", 1, [key + "_base", key + "_scale", "mix_tmp", "mix"])
  } else if g.tp >= 0 || g.rows > 1 {
    g.run("mix_logits_n", 25, ["x", key + "_fn", "mix", "token"], reuse=g.rows)
    g.run("mix", 1, [key + "_base", key + "_scale", "mix"])
  } else {
    g.run("mix_logits", 25, ["x", key + "_fn", "mix"])
    g.run("mix", 1, [key + "_base", key + "_scale", "mix"])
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
  depth : Int32,
) -> @device.OrderedKernelExecutor raise {
  let is_dyn = rows >= 7 &&
    rows != CHUNK &&
    rows != g.pf.width &&
    rows != 128 &&
    rows != 32 &&
    rows != 8
  let tag = if is_dyn { "dyn:" } else { "" }
  let direct = g.batch.second >= 0 || pos + rows <= DIRECT_KEYS
  let parts = g.dec.kv_parts(pos, rows)
  let pos_band = if rows > 6 || !g.dec.short_idx_skip {
    0
  } else if pos + rows <= 512 {
    1
  } else if pos + rows <= 1024 {
    2
  } else {
    3
  }
  let key = "\{tag}\{depth}/\{direct}/\{pos_band}/\{parts}/\{g.lane}/\{g.batch.second}/\{rows}/\{sparse}/\{head}/\{g.large[g.lane]}/\{fault}"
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
  g.collapsed_next = false
  g.rows = rows
  for
    l in (if g.tp >= 0 { 0 } else { rank * 20 })..<(if g.tp >= 0 {
      40
    } else {
      rank * 20 + 20
    }) {
    g.token = attention_metadata(l)
    g.layer_id = l
    g.shard = "shard\{l}"
    let p = "layers.\{l}."
    if l == 0 {
      g.run("embed", 80, ["token", "embed.weight", "x", "mix", "visual"])
    }
    if l == 1 || l == 14 {
      guard !g.collapsed_next else {
        fail("unconsumed fused collapse before engram")
      }
      g.exchange("tp_eng", "eng\{l}")
      let en = p + "engram."
      if g.tp >= 0 {
        if g.rows >= KEEP && g.pf.dense_tiles {
          g.run(
            "prefill_eng_bf16",
            100,
            ["eng\{l}", en + "wkv.weight", "eng_out", "link", "token"],
            reuse=128,
          )
        } else if g.rows >= KEEP {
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
    if l == 20 && (depth == REPLAY_BODY || depth == REPLAY_END) {
      // Keep mix intact for the decoder. The global compressor needs only
      // the normalized residual, not the next layer's mixing coefficients.
      g.run("collapse", 1, ["x", "mix", p + "attn_norm.weight", "in"])
      g.compress(l, l, p + "attn.")
      if depth == REPLAY_BODY {
        break
      }
      g.rows = KEEP
      g.run("replay_compact", 1, ["token0", "token1", "x", "mix"])
    }
    if cone_stop(l, depth) {
      // Layers at or beyond this depth have no live outputs. The global KV and
      // index compressor see exactly the same normalized layer-20 input.
      if l == 20 {
        g.branch(p, "attn")
        g.compress(20, 20, p + "attn.")
      }
      for j in l..<40 {
        g.run("window_clear_tail", 1, ["token", "window\{j}"], reuse=rows / 128)
      }
      break
    }
    g.attention(
      l,
      p,
      sparse,
      direct,
      if fault {
        Some(key)
      } else {
        None
      },
      replay_decoder(l, depth),
      pos,
    )
    let next_norm = if depth == 40 && l < 39 && l != 0 && l != 13 {
      Some("layers.\{l + 1}.attn_norm.weight")
    } else {
      None
    }
    g.experts(p, next_norm~)
    guard g.deferred_mix is None else { fail("unjoined expert coefficients") }
    if g.tp >= 0 && l >= 37 {
      g.run("capture_mean_\{l - 37}", 20, ["x", "cap"])
    }
  }
  guard !g.collapsed_next else {
    fail("unconsumed fused collapse at end of plan")
  }
  if g.tp >= 0 && (depth == 40 || depth == REPLAY_END) {
    g.shard = "shard39"
    g.run("transform_h", 15360 / 128, [
      "shard39", "mtp.0.main_proj", "ids", "cap", "mtp_hx", "token",
    ])
    let main_rows = if g.rows >= 17 {
      32
    } else if g.rows >= 7 {
      8
    } else {
      g.rows
    }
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
  depth~ : Int32 = 40,
) -> @device.OrderedKernelExecutor raise {
  let rows = ids.length()
  let packed = g.batch.second >= 0
  guard (if depth < 40 {
    !packed && !head && g.pf.valid_cut(pos, rows, depth)
  } else if packed {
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
  let q = g.plan(rank, rows, need_index, head, fault, pos, depth)
  q.launch_captured()
  q.record_completion()
  q
}

///|
fn finish(q : @device.OrderedKernelExecutor) -> Unit raise {
  q.wait_completion()
  q.reset()
}
