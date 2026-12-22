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
  if !g.pf.pack || g.rows < 128 || g.batch.second >= 0 {
    return false
  }
  let packed = "e4/" + w
  if g.regions.get(packed) is None {
    return false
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
