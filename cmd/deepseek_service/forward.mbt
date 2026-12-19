///|
fn GPU::project(
  g : GPU,
  w : String,
  x : String,
  y : String,
  n : Int32,
) -> Unit raise {
  guard g.shapes.get(w) is Some(symbol) else { fail("missing matrix " + w) }
  g.run(symbol, n / 128, ["token", x, w + ".trellis", w + ".suh", w + ".svh", y])
}

///|
fn GPU::branch(g : GPU, p : String, which : String) -> Unit raise {
  let key = p + "hc_" + which
  g.run("collapse", 1, ["x", "mix", p + which + "_norm.weight", "in"])
  g.run("mix_logits", 25, ["x", key + "_fn", "mix"])
  g.run("mix", 1, [key + "_base", key + "_scale", "mix"])
}

///|
fn GPU::attention(g : GPU, l : Int32, p : String) -> Unit raise {
  g.branch(p, "attn")
  let a = p + "attn."
  g.project(a + "wq_a", "in", "qa", 1280)
  g.run("q_norm", 1, ["qa", a + "q_norm.weight"])
  g.project(a + "wq_b", "qa", "q", 32768)
  g.project(a + "wkv", "in", "kv", 512)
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
  }
  g.run("attend", 64, ["token", "q", win, cache, a + "attn_sink", "attention"])
  for j in 0..<8 {
    g.project(a + "wo_a.slice.\{j}", "o_in\{j}", "o_out\{j}", 1024)
  }
  g.project(a + "wo_b", "oa", "out", 5120)
  g.run("scatter", 20, ["x", "mix", "out"])
}

///|
fn GPU::experts(g : GPU, p : String) -> Unit raise {
  g.branch(p, "ffn")
  let f = p + "ffn."
  g.run("f16mv", 48, ["in", f + "gate.weight", "router"])
  g.run("select6", 1, ["router", f + "gate.bias", "ids", "prob"])
  let ids = g.get("ids")
  for j in 0..<7 {
    let prefix = if j == 6 {
      f + "shared_experts."
    } else {
      let id = le(ids, j * 4)
      guard id >= 0 && id < 384 else { fail("invalid router result") }
      f + "experts.\{id}."
    }
    g.project(prefix + "w1", "in", "gate", 2304)
    g.project(prefix + "w3", "in", "up", 2304)
    g.run("swiglu", 9, ["gate", "up", "act"])
    g.project(prefix + "w2", "act", "part\{j}", 5120)
  }
  g.run("combine", 20, ["partial", "prob", "out"])
  g.run("scatter", 20, ["x", "mix", "out"])
}

///|
fn GPU::step(
  g : GPU,
  rank : Int32,
  id : Int32,
  pos : Int32,
  engram : Array[Bytes],
) -> Unit raise {
  guard pos >= 0 && pos < 512 && id >= 0 && id < 129280 else {
    fail("invalid token or position")
  }
  for l in (20 * rank)..<(20 * rank + 20) {
    if l == 0 || l == 2 || l == 20 || l == 37 {
      let t = @buffer.Buffer()
      for
        v in [
          id,
          pos,
          if l < 2 || l >= 37 {
            0
          } else if l < 20 {
            2
          } else {
            1
          },
          1,
        ] {
        t.write_int_le(v)
      }
      g.put("token", t.to_bytes())
    }
    let p = "layers.\{l}."
    if l == 0 {
      g.run("embed", 80, ["token", "embed.weight", "x", "mix"])
    }
    if l == 1 || l == 14 {
      let en = p + "engram."
      g.put("eng", engram[if l == 1 { 0 } else { 1 }])
      g.run("f16mv", 3200, ["eng", en + "wkv.weight", "eng_out"])
      g.run("engram", 4, ["x", "eng_out", en + "q_weight", en + "k_weight"])
    }
    g.attention(l, p)
    g.experts(p)
  }
}

///|
fn GPU::next_token(g : GPU) -> Int32 raise {
  g.run("collapse", 1, ["x", "mix", "norm.weight", "in"])
  g.project("head", "in", "head_out", 129280)
  let logits = g.get("head_out")
  let mut best = -1
  let mut max = -1.0e30F
  for i in 0..<129280 {
    let bits = (logits[i * 2].to_uint() << 16) |
      (logits[i * 2 + 1].to_uint() << 24)
    let v = Float::reinterpret_from_uint(bits)
    guard !v.is_nan() && !v.is_inf() else { fail("invalid logits") }
    if v > max {
      max = v
      best = i
    }
  }
  best
}
