///|
fn is_vision_tensor(key : String) -> Bool {
  key.has_prefix("vision.") ||
  key.has_prefix("aligner.") ||
  key == "image_start" ||
  key == "image_newline" ||
  key == "image_end"
}

///|
fn check_vision_tensor(key : String, t : Json) -> Unit raise {
  let shape = if key.has_suffix("patch_embed.proj.weight") {
    [1024, 588]
  } else if key.has_suffix("wqkv.weight") {
    [3072, 1024]
  } else if key.has_suffix("wqkv.bias") {
    [3072]
  } else if key.has_suffix("wo.weight") {
    [1024, 1024]
  } else if key.has_suffix("mlp.w1.weight") {
    [5632, 1024]
  } else if key.has_suffix("mlp.w2.weight") {
    [1024, 2816]
  } else if key == "aligner.w1.weight" {
    [5120, 9216]
  } else if key == "aligner.w2.weight" {
    [5120, 5120]
  } else if key.has_prefix("vision.") {
    [1024]
  } else {
    [5120]
  }
  guard t
    is {
      "dtype": "BF16",
      "shape": Array(dims),
      "data_offsets": [Number(lo, ..), Number(hi, ..)],
      ..
    } &&
    dims.length() == shape.length() else {
    fail("vision header " + key)
  }
  let mut size = 2
  for i, v in shape {
    guard dims[i] is Number(value, ..) && value == v.to_double() else {
      fail("vision shape " + key)
    }
    size *= v
  }
  guard hi - lo == size.to_double() else { fail("vision bytes " + key) }
}

///|
/// Scratch is independent of the text KV pool. The leader reuses the same
/// buffers for successive images. 1024 visual slots allow at most 9x1024 patches.
fn GPU::init_vision(g : GPU) -> Unit raise {
  if g.tp != 0 {
    return
  }
  g.buffer("v_grid", 28)
  g.buffer("v_pixels", 16777216 * 3)
  for name in ["v_state", "v_norm", "v_attn"] {
    g.buffer(name, 9216 * 1024 * 2)
  }
  g.buffer("v_qkv", 9216 * 3072 * 2)
  g.buffer("v_hidden", 9216 * 5632 * 2)
  g.buffer("v_rows", 1024 * ROW_BYTES)
}

///|
fn GPU::encode_image(g : GPU, input : VisionInput) -> Bytes raise {
  guard g.tp == 0 else { fail("vision requires leader") }
  let grid = input.grid
  let n = grid.h * grid.w
  let m = (grid.h + 2) / 3 * ((grid.w + 2) / 3)
  guard n > 0 && n <= 9216 && m <= 1024 && grid.slots() <= 1024 else {
    fail("invalid image grid")
  }
  let b = @buffer.Buffer()
  for
    v in [
      input.image.width(),
      input.image.height(),
      grid.w,
      grid.h,
      n,
      m,
      grid.slots(),
    ] {
    b.write_int_le(v)
  }
  g.put("v_grid", b.to_bytes())
  g.put("v_pixels", input.image.data())
  g.launches.clear()
  defer g.launches.clear()
  g.rows = n
  g.run("vit_pixels", 1, ["v_grid", "v_pixels", "v_hidden"])
  fn linear(
    op : String,
    key : String,
    x : String,
    y : String,
    width : Int32,
  ) -> Unit raise {
    let w = key + ".weight"
    let bias = op != "gate" && op != "down"
    g.run(
      "vit_" + op,
      width / 64,
      ["v_grid", x, w, if bias { key + ".bias" } else { w }, y],
      reuse=32,
    )
  }
  linear("patch", "vision.patch_embed.proj", "v_hidden", "v_state", 1024)
  for l in 0..<32 {
    let p = "vision.blocks.\{l}."
    g.run("vit_norm", 1, ["v_state", p + "norm1.weight", "v_norm"])
    linear("qkv", p + "attn.wqkv", "v_norm", "v_qkv", 3072)
    g.run("vit_rope", 1, ["v_grid", "v_qkv"])
    g.run("vit_attend", 16, ["v_grid", "v_qkv", "v_attn"])
    linear("out", p + "attn.wo", "v_attn", "v_state", 1024)
    g.run("vit_norm", 1, ["v_state", p + "norm2.weight", "v_norm"])
    linear("gate", p + "mlp.w1", "v_norm", "v_hidden", 5632)
    g.run("vit_silu", 1, ["v_hidden", "v_qkv"])
    linear("down", p + "mlp.w2", "v_qkv", "v_state", 1024)
  }
  g.run("vit_norm", 1, ["v_state", "vision.norm.weight", "v_norm"])
  g.rows = m
  g.run("vit_unfold", 1, ["v_grid", "v_norm", "v_hidden"])
  linear("proj1", "aligner.w1", "v_hidden", "v_state", 5120)
  g.run("vit_gelu", 1, ["v_state"])
  linear("proj2", "aligner.w2", "v_state", "v_norm", 5120)
  g.rows = grid.slots()
  g.run("vit_pack", 1, [
    "v_grid", "v_norm", "image_start", "image_newline", "image_end", "v_rows",
  ])
  let q = g.ctx.create_ordered_kernel_executor(
    g.stream,
    g.launches[:],
    policy=OrderedKernelCaptureRequired,
  )
  defer q.close()
  q.launch_captured()
  q.record_completion()
  finish(q)
  g.buffers["v_rows"].copy_to_host(0L, (grid.slots() * ROW_BYTES).to_int64())
}
