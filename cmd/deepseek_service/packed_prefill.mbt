///|
/// Non-overlapping packed weight planes on one rank. Exclude WO-B (FP32
/// split reduction), experts, draft layers and every decode-only matrix.
fn packed_shapes(layer : Int32) -> Array[(String, Int32, Int32, Int32)] {
  let shapes = [
    ("wq_a", 5120, 1280, 1),
    ("wq_b", 1280, 16384, 1),
    ("wkv", 5120, 512, 1),
    ("wo_a", 4096, 1024, 4),
  ]
  if index_layer(layer) {
    shapes.push(("indexer.wq_b", 1280, 4096, 1))
  }
  shapes
}

///|
/// All data and offsets belong to this GPU. Capture packing only once,
/// after peer setup and weight loading, never in a request graph.
fn GPU::pack_prefill(g : GPU) -> Unit raise {
  if !g.pf.pack {
    return
  }
  let mut bytes = 0L
  g.buffer("x_e4", g.scratch_rows() * 4 * 4096)
  for layer in 0..<40 {
    if g.pf.dense_tiles {
      for which in ["attn", "ffn"] {
        let key = "layers.\{layer}.hc_\{which}_fn"
        let dst = "bf16/" + key
        let size = 24 * 4 * 5120 * 2
        g.buffer(dst, size)
        bytes += size.to_int64()
        g.emit("pack_mix_bf16", 3, [key, dst], 4 * 5120 / 128, 1, false)
      }
    }
    for (name, k, n, planes) in packed_shapes(layer) {
      let w = "layers.\{layer}.attn." + name
      let hb = g.bits[w]
      let dst = "e4/" + w
      g.buffer(dst, k * n * planes)
      bytes += (k * n * planes).to_int64()
      g.emit(
        "prefill_pack_\{hb}",
        n / 128,
        ["shard\{layer}", w, dst, "link"],
        k / 32,
        planes,
        false,
      )
    }
    // Pack wo_b (K=4096/rank, N=5120) and Shared Expert 384 (GU + Down).
    let wob = "layers.\{layer}.attn.wo_b"
    let wob_hb = g.bits[wob]
    let wob_dst = "e4/" + wob
    g.buffer(wob_dst, 4096 * 5120)
    bytes += (4096 * 5120).to_int64()
    g.emit(
      "prefill_pack_wo_\{wob_hb}",
      5120 / 128,
      ["shard\{layer}", wob, wob_dst, "link"],
      4096 / 32,
      1,
      false,
    )
    let ffn = "layers.\{layer}.ffn."
    let sh_gu = "e4/" + ffn + "sh_gu"
    g.buffer(sh_gu, 5120 * 1152 * 2)
    bytes += (5120 * 1152 * 2).to_int64()
    g.emit(
      "prefill_pack_sh_10",
      1152 / 128,
      ["shard\{layer}", ffn, sh_gu],
      5120 / 32,
      2,
      false,
    )
    let sh_down = "e4/" + ffn + "sh_down"
    g.buffer(sh_down, 1152 * 5120)
    bytes += (1152 * 5120).to_int64()
    g.emit(
      "prefill_pack_sh_10",
      5120 / 128,
      ["shard\{layer}", ffn, sh_down],
      1152 / 32,
      1,
      false,
    )
  }
  if g.pf.dense_tiles {
    for m in 0..<3 {
      for which in ["attn", "ffn"] {
        let key = "mtp.\{m}.hc_\{which}_fn"
        if g.regions.get(key) is Some(_) {
          let dst = "bf16/" + key
          let size = 24 * 4 * 5120 * 2
          g.buffer(dst, size)
          bytes += size.to_int64()
          g.emit("pack_mix_bf16", 3, [key, dst], 4 * 5120 / 128, 1, false)
        }
      }
    }
  }
  let q = g.ctx.create_ordered_kernel_executor(
    g.stream,
    g.launches[:],
    policy=OrderedKernelCaptureRequired,
  )
  defer (q.close() catch { _ => () })
  println("prefill_pack matrices=\{g.launches.length()} bytes=\{bytes}")
  g.launches.clear()
  q.launch_captured()
  q.record_completion()
  finish(q)
}

///|
fn GPU::packed_project(
  g : GPU,
  w : String,
  x : String,
  y : String,
  k : Int32,
  n : Int32,
  slots : Int32,
) -> Bool raise {
  if !g.pf.pack || g.rows < KEEP || g.batch.second >= 0 {
    return false
  }
  let packed = "e4/" + w
  if g.regions.get(packed) is None {
    return false
  }
  if k == 8192 {
    g.run("transform_e4_wo", 4096 / 128, [g.shard, w, x, "x_e4", "link"])
    g.run(
      "prefill_gemm_wo",
      5120 / 128,
      [packed, "x_e4", "oa_sum", "token"],
      reuse=128,
    )
    g.reduce_scatter(Some(w))
    return true
  }
  let planes = if slots == 8 { 4 } else { 1 }
  let local_n = if n == 32768 { n / 2 } else { n }
  g.run("transform_e4", k / 128, [g.shard, w, x, "x_e4", "link"], slots=planes)
  g.run(
    "prefill_gemm",
    local_n / 128,
    [g.shard, w, packed, "x_e4", y, "link", "token"],
    slots=planes,
    reuse=128,
  )
  true
}
