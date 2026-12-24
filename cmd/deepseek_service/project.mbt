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
  if g.packed_project(w, x, y, k, n, slots) {
    return
  }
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
    if g.tp >= 0 &&
      g.rows == 6 &&
      slots == 8 &&
      k == 4096 &&
      n == 1024 &&
      w.has_prefix("layers.") &&
      g.bits.get(w).unwrap_or(10) == 10 {
      g.emit(
        "reduce_decode_woa",
        n / 32,
        [g.shard, w, "hx", "split", "link"],
        1,
        4,
        false,
      )
      g.emit(
        "mat_decode_finish_woa",
        n / 128,
        [g.shard, w, "split", y, "link"],
        6,
        4,
        false,
      )
      return
    }
    if g.tp >= 0 &&
      g.rows == 6 &&
      slots == 1 &&
      w.has_prefix("layers.") &&
      g.bits.get(w).unwrap_or(10) == 10 {
      if k == 1280 && n == 32768 {
        g.emit(
          "mat_decode_qb",
          128,
          [g.shard, w, "hx", y, "link", "qb_lane\{g.layer_id}"],
          1,
          1,
          false,
        )
        return
      }
      if (k == 5120 && (n == 1280 || n == 512)) || (k == 8192 && n == 5120) {
        g.emit(
          "reduce_decode_\{n}",
          n / 32,
          [g.shard, w, "hx", if k == 8192 { "oa_sum" } else { "split" }, "link"],
          1,
          1,
          false,
        )
        if k == 8192 {
          g.exchange_scatter("oa_sum", Some(w))
        } else {
          g.run("mat_decode_finish", n / 128, [g.shard, w, "split", y])
        }
        return
      }
    }
    // wq_b (k=1280, n=32768, 16384/rank -> 128 CTAs = 2.67 waves on 48 SMs):
    // run directly without Split-K or mat_merge (unified across widths 1..6).
    if g.tp >= 0 && slots == 1 && k == 1280 && n == 32768 {
      let hb = g.bits.get(w).unwrap_or(10)
      g.run(
        "mat_wqb_tp_\{g.rows}_hb\{hb}",
        128,
        [g.shard, w, "hx", y, "link"],
        reuse=g.rows,
      )
      return
    }
    // Opt-in sharded replicated wq_a (640 outputs/rank + 7.6 KB RoCE allgather).
    if g.tp >= 0 &&
      g.dec.shard_replicated &&
      slots == 1 &&
      k == 5120 &&
      n == 1280 &&
      g.bits.get(w).unwrap_or(10) == 10 {
      g.run(
        "mat_wqa_shard_\{g.rows}_hb10",
        5,
        [g.shard, w, "hx", y, "link"],
        reuse=g.rows,
      )
      g.run("tp_allgather_wqa", 1, ["link", y, "token"], reuse=g.rows)
      return
    }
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
      g.exchange_scatter("oa_sum", Some(w))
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
  let weight_tile = if g.pf.fp8 && g.rows >= KEEP { "32_e4" } else { "32" }
  if g.tp >= 0 && (slots > 1 || n == 32768) {
    let is_mma = group >= 8
    let hb = g.bits.get(w).unwrap_or(10)
    g.run(
      if group == 1 {
        "mat_tp"
      } else if group == 32 {
        "mat_tp_\{weight_tile}_hb\{hb}"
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
    "mat_\{weight_tile}_hb\{hb}"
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
