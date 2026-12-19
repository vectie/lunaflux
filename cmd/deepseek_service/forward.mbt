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
  let group = if g.rows == CHUNK && (slots == 1 || slots == 8) { 4 } else { 1 }
  g.run("transform", k / 128, [g.shard, w, "ids", x, "hx"], slots~)
  g.run(
    if group == 1 {
      "mat_single"
    } else {
      "mat_four"
    },
    n / 256,
    [g.shard, w, "ids", "hx", y],
    slots~,
    reuse=group,
  )
}

///|
fn GPU::branch(g : GPU, p : String, which : String) -> Unit raise {
  let key = p + "hc_" + which
  g.run("collapse", 1, ["x", "mix", p + which + "_norm.weight", "in"])
  g.run("mix_logits", 25, ["x", key + "_fn", "mix"])
  g.run("mix", 1, [key + "_base", key + "_scale", "mix"])
}

///|
fn GPU::attention(g : GPU, l : Int32, p : String, sparse : Bool) -> Unit raise {
  g.branch(p, "attn")
  let a = p + "attn."
  g.project(a + "wq_a", "in", "qa", 5120, 1280)
  g.run("q_norm", 1, ["qa", a + "q_norm.weight"])
  g.project(a + "wq_b", "qa", "q", 1280, 32768)
  g.project(a + "wkv", "in", "kv", 5120, 512)
  let win = "window\{l%20}"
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
    g.run("f16mv", 64, ["in", c + "wkv.weight", "pooled"])
    if l != 20 {
      g.run("f16mv", 64, ["in", c + "wgate.weight", "scores"])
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
    g.run("f16mv", 16, ["pooled", a + "indexer.wk.weight", "ik"])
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
    g.run("f16mv", 4, ["in", a + "indexer.weights_proj.weight", "iw"])
    let stages = if l > 20 { 2 } else { 1 }
    g.run(
      "index_score",
      1024,
      ["token", "iq", "iw", "keys\{src}", "list", "score"],
      slots=stages,
    )
    if l == 20 {
      g.run("block_max", 128, ["token", "score", "maxima"])
      g.run("pick_blocks", 1, ["token", "maxima", "list"])
    }
    g.run("pick_keys", 1, ["token", "score", "list", "sel"], slots=stages)
  }
  g.run("attend", 64, [
    "token",
    "q",
    win,
    cache,
    a + "attn_sink",
    "sel",
    "attention",
  ])
  g.project(a + "wo_a", "attention", "oa", 4096, 1024, slots=8)
  g.project(a + "wo_b", "oa", "out", 8192, 5120)
  g.run("scatter", 20, ["x", "mix", "out"])
}

///|
fn GPU::experts(g : GPU, p : String) -> Unit raise {
  g.branch(p, "ffn")
  let f = p + "ffn."
  g.run("f16mv", 48, ["in", f + "gate.weight", "router"])
  g.run("select6", 1, ["router", f + "gate.bias", "ids", "prob"])
  g.project(f, "in", "gu", 5120, 2304, slots=14)
  g.run("swiglu", 9, ["gu", "act"], slots=7)
  g.project(f, "act", "partial", 2304, 5120, slots=7)
  g.run("combine", 20, ["partial", "prob", "out"])
  g.run("scatter", 20, ["x", "mix", "out"])
}

///|
fn GPU::plan(
  g : GPU,
  rank : Int32,
  rows : Int32,
  sparse : Bool,
  head : Bool,
) -> @device.OrderedKernelExecutor raise {
  let key = "\{rows}/\{sparse}/\{head}"
  if g.graphs.get(key) is Some(q) {
    return q
  }
  g.launches.clear()
  g.rows = rows
  for l in (rank * 20)..<(rank * 20 + 20) {
    g.token = if l < 2 || l >= 37 {
      "token0"
    } else if l < 20 {
      "token2"
    } else {
      "token1"
    }
    g.shard = "shard\{l}"
    let p = "layers.\{l}."
    if l == 0 {
      g.run("embed", 80, ["token", "embed.weight", "x", "mix"])
    }
    if l == 1 || l == 14 {
      let en = p + "engram."
      g.run("f16mv", 3200, ["eng\{l}", en + "wkv.weight", "eng_out"])
      g.run("engram", 4, ["x", "eng_out", en + "q_weight", en + "k_weight"])
    }
    g.attention(l, p, sparse)
    g.experts(p)
  }
  if head {
    g.rows = 1
    g.run("collapse", 1, ["x\{rows}", "mix\{rows}", "norm.weight", "in"])
    g.project("head", "in", "head_out", 5120, 129280)
    g.run("argmax", 1, ["head_out", "chosen"])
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
  guard valid_chunk(pos, rows) else { fail("invalid chunk") }
  for ratio in [0, if rank == 0 { 2 } else { 1 }] {
    let b = @buffer.Buffer()
    for j, id in ids {
      guard id >= 0 && id < 129280 else { fail("invalid token") }
      b.write_int_le(id)
      b.write_int_le(pos + j)
      b.write_int_le(ratio)
      b.write_int_le(rows)
    }
    g.put("token\{ratio}", b.to_bytes())
  }
  let need_index = (pos + rows) / (if rank == 0 { 2 } else { 1 }) > 512
  let q = g.plan(rank, rows, need_index, head)
  q.launch_captured()
  q.record_completion()
  q
}

///|
fn finish(q : @device.OrderedKernelExecutor) -> Unit raise {
  q.wait_completion()
  q.reset()
}
