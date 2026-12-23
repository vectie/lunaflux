///|
/// RoCE alternates two receive slots in its 16 MiB allocation. Only one
/// slot is available to the current reduction. Each BF16 row is 10 KiB.
const REDUCE_ROW_BYTES : Int32 = 5120 * 2

///|
const REDUCE_ROWS : Int32 = 8 * 1024 * 1024 / REDUCE_ROW_BYTES

///|
fn reduce_stripes(rows : Int32) -> Array[(Int32, Int32)] {
  let stripes = []
  for base = 0; base < rows; base = base + REDUCE_ROWS {
    stripes.push((base, (rows - base).min(REDUCE_ROWS)))
  }
  stripes
}

///|
/// Bind slices at startup. The expert path reuses the first half of
/// each FP32 output slice for the rounded local contributions.
fn GPU::reduce_views(g : GPU) -> Unit raise {
  // One device pointer per ordered TP stream. The scatter consumes it
  // before the next publisher can advance either alternating RX slot.
  if g.regions.get("tp_rx") is None {
    g.buffer("tp_rx", 8)
  }
  for (base, n) in reduce_stripes(g.pf.width) {
    for
      (key, stride) in [
        ("oa_sum", REDUCE_ROW_BYTES * 2),
        ("partial", REDUCE_ROW_BYTES * 7),
        ("prob", 6 * 4),
        ("x", REDUCE_ROW_BYTES * 4),
        ("mix", 25 * 4),
      ] {
      g.view_slice("\{key}/tp/\{base}", key, base * stride, n * stride)
    }
  }
}

///|
/// Only called from single-request packed prefill while building a graph.
/// Every producer completes before publication. The receiver consumes this
/// stripe before the next one can overwrite either the scratch or the slot.
fn GPU::reduce_scatter(g : GPU, wo : String?) -> Unit raise {
  if !g.pf.fused_reduce {
    if wo is None {
      g.run("combine_tp", 20, ["partial", "prob", "oa_sum"])
    }
    g.exchange("tp_sum", "oa_sum")
    if wo is Some(w) {
      g.run("mat_finish_scatter", 40, [g.shard, w, "oa_sum", "x", "mix"])
    } else {
      g.run("scatter_f32", 20, ["x", "mix", "oa_sum"])
    }
    return
  }
  for (base, n) in reduce_stripes(g.rows) {
    let sum = "oa_sum/tp/\{base}"
    let x = "x/tp/\{base}"
    let mix = "mix/tp/\{base}"
    if wo is Some(_) {
      g.emit("tp_sum_bf16_pack_0", 5, ["link", "token", sum], n, 1, false)
    } else {
      g.emit(
        "tp_expert_pack",
        20,
        ["link", "partial/tp/\{base}", "prob/tp/\{base}", sum],
        n,
        1,
        false,
      )
    }
    g.emit("tp_publish_bf16", 1, ["link", "tp_rx"], n, 1, false)
    if wo is Some(w) {
      g.emit(
        "mat_reduce_scatter",
        40,
        ["tp_rx", g.shard, w, sum, x, mix],
        n,
        1,
        false,
      )
    } else {
      g.emit("tp_expert_scatter", 20, ["tp_rx", sum, x, mix], n, 1, false)
    }
  }
}
