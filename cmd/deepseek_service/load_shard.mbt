///|
fn GPU::load_shard(
  g : GPU,
  file : @root.ApprovedFile,
  size : Int64,
  layer : Int32,
) -> Unit raise {
  guard file.stamp().byte_count() == size else { fail("modified shard size") }
  let n = le(read(file, 0L, 8), 0)
  guard n > 0 && n < 33554432 else { fail("corrupt header size") }
  let start = 8L + n.to_int64()
  guard @json.parse(@utf8.decode(read(file, 8L, n))) is Object(entries) else {
    fail("header")
  }
  let cuts : Array[(Int64, String, Int32, Int32)] = []
  let offsets : Map[String, Int64] = Map([])
  let mut total = 0L
  for key, t in entries {
    if !(g.tp == 0 && is_vision_tensor(key)) &&
      !key.has_prefix("layers.") &&
      key != "embed.weight" &&
      key != "norm.weight" &&
      !key.has_prefix("head.") &&
      !(g.tp >= 0 && key.has_prefix("mtp.")) {
      continue
    }
    guard t is { "data_offsets": [Number(lo, ..), Number(hi, ..)], .. } &&
      hi > lo &&
      hi.to_int64() <= size - start &&
      lo >= 0.0 &&
      hi - lo <= 2147483647.0 else {
      fail("invalid tensor extent")
    }
    let len = (hi - lo).to_int()
    let is_row_half = g.tp >= 0 &&
      (
        (
          key.contains(".ffn.") &&
          key.contains(".w2.") &&
          key.has_suffix(".trellis")
        ) ||
        key.has_suffix(".engram.wkv.weight") ||
        key.has_suffix(".markov_w2.weight")
      )
    let strip = if g.tp >= 0 &&
      (
        (
          key.contains(".ffn.") &&
          !key.contains(".w2.") &&
          key.has_suffix(".trellis")
        ) ||
        key == "head.trellis"
      ) {
      guard t
        is { "shape": [Number(kt, ..), Number(nt, ..), Number(w, ..)], .. } &&
        kt > 0.0 &&
        nt.to_int() % 16 == 0 &&
        kt * nt * w * 2.0 == hi - lo else {
        fail("invalid TP tile extent")
      }
      len / (2 * kt.to_int())
    } else if is_row_half {
      -1
    } else {
      0
    }
    cuts.push((lo.to_int64(), key, len, strip))
    total += ((if strip != 0 { len / 2 } else { len }).to_int64() + 15L) & -16L
  }
  let span = if g.tp < 0 { size - start } else { total }
  let a = g.allocate(span)
  let mut pos = 0L
  let block = FixedArray::make(16777216, b'\x00')
  if g.tp >= 0 {
    // EXL3 is [K/16,N/16,words]. Selecting halves of the entire file
    // would split K and invalidate the 128-column post transform.
    cuts.sort_by(fn(a, b) { a.0.compare(b.0) })
    for (off, key, len, strip) in cuts {
      offsets[key] = pos
      if strip == -1 {
        // Row-sharded w2.trellis: contiguous half along K (K/2 = 1152 = 9*128).
        let markov = key == "mtp.2.markov_head.markov_w2.weight"
        if markov && len != 129280 * 256 * 2 {
          fail("invalid Markov projection size")
        }
        let half = len / 2
        let base_off = start + off + (g.tp * half).to_int64()
        let mut consumed = 0
        while consumed < half {
          let take = (half - consumed).min(block.length())
          file.read_exactly_at(
            block,
            destination_offset=0,
            byte_count=take,
            position=base_off + consumed.to_int64(),
          )
          if markov {
            pack_markov_rows(block, take)
          }
          g.ctx.copy_from_fixed_host(a, block, 0L, pos, take.to_int64())
          pos += take.to_int64()
          consumed += take
        }
        pos = (pos + 15L) & -16L
        continue
      }
      let mut consumed = 0
      let step = if strip == 0 {
        block.length()
      } else {
        block.length() / (strip * 2) * (strip * 2)
      }
      guard step > 0 else { fail("TP strip too large") }
      while consumed < len {
        let take = (len - consumed).min(step)
        file.read_exactly_at(
          block,
          destination_offset=0,
          byte_count=take,
          position=start + off + consumed.to_int64(),
        )
        if strip > 0 {
          for i in 0..<(take / (strip * 2)) {
            block.blit_to(
              block,
              len=strip,
              src_offset=(2 * i + g.tp) * strip,
              dst_offset=i * strip,
            )
          }
        }
        let kept = if strip == 0 { take } else { take / 2 }
        g.ctx.copy_from_fixed_host(a, block, 0L, pos, kept.to_int64())
        pos += kept.to_int64()
        consumed += take
      }
      pos = (pos + 15L) & -16L
    }
  } else {
    while pos < size - start {
      let len = (size - start - pos).min(block.length().to_int64()).to_int()
      file.read_exactly_at(
        block,
        destination_offset=0,
        byte_count=len,
        position=start + pos,
      )
      g.ctx.copy_from_fixed_host(a, block, 0L, pos, len.to_int64())
      pos += len.to_int64()
    }
  }
  g.regions["shard\{layer}"] = region(a, 0L, span)
  let shapes : Map[String, (Int32, Int32, Int32)] = Map([])
  for key, t in entries {
    // Shards group tensors by byte budget. Engram 1 lives in shard 0.
    if !(g.tp == 0 && is_vision_tensor(key)) &&
      !key.has_prefix("layers.") &&
      key != "embed.weight" &&
      key != "norm.weight" &&
      !key.has_prefix("head.") &&
      !(g.tp >= 0 && key.has_prefix("mtp.")) {
      continue
    }
    guard t is { "data_offsets": [Number(lo, ..), Number(hi, ..)], .. } else {
      fail("offsets")
    }
    if g.tp < 0 {
      offsets[key] = lo.to_int64()
    }
    if g.tp == 0 && is_vision_tensor(key) {
      check_vision_tensor(key, t)
    }
    if !key.has_suffix(".trellis") {
      let reg_len = if g.tp >= 0 &&
        (
          key.has_suffix(".engram.wkv.weight") ||
          key.has_suffix(".markov_w2.weight")
        ) {
        (hi - lo).to_int64() / 2L
      } else {
        (hi - lo).to_int64()
      }
      g.regions[key] = region(a, offsets[key], reg_len)
    }
    if key.has_suffix(".trellis") {
      guard t is { "shape": [Number(k, ..), Number(m, ..), Number(w, ..)], .. } else {
        fail("EXL3 shape")
      }
      let name = key[:key.length() - 8].to_owned()
      shapes[name] = (k.to_int() * 16, m.to_int() * 16, w.to_int())
    }
  }
  // Validate the checkpoint layout once before handing offsets to CUDA.
  fn table(
    id : String,
    keys : Array[String],
    k : Int32,
    n : Int32,
  ) -> Unit raise {
    let data = @buffer.Buffer()
    let mut first_hb = 0
    for j, key in keys {
      if key == "" {
        data.write_int64_le(-1L)
        data.write_int64_le(0L)
        data.write_int64_le(0L)
        data.write_int64_le(0L)
        continue
      }
      let down = keys.length() > 8 && j % 3 == 2
      let (kin, nout) = if down { (n, k) } else { (k, n) }
      guard shapes.get(key) is Some((a, b, w)) &&
        a == kin &&
        b == nout &&
        (w == 40 || w == 48 || w == 64 || w == 80 || w == 96) else {
        fail("unexpected matrix " + key)
      }
      if first_hb == 0 {
        first_hb = w / 8
      }
      for
        (suffix, bytes) in [
          (".trellis", kin * nout / 128 * w),
          (".suh", kin * 2),
          (".svh", nout * 2),
        ] {
        let name = key + suffix
        guard offsets.get(name) is Some(off) &&
          entries.get(name)
          is Some({ "data_offsets": [Number(lo, ..), Number(hi, ..)], .. }) &&
          (hi - lo).to_int64() == bytes.to_int64() else {
          fail("invalid matrix extent " + name)
        }
        data.write_int64_le(off)
      }
      data.write_int64_le((w / 8).to_int64())
    }
    g.bits[id] = first_hb
    g.buffer(id, data.length())
    g.put(id, data.to_bytes())
  }
  fn build_mtp_tables(m : Int32) -> Unit raise {
    let mp = "mtp.\{m}."
    let ma = mp + "attn."
    let mf = mp + "ffn."
    let mkeys = []
    for i in 0..<385 {
      if i < 128 {
        for suffix in ["w1", "w3", "w2"] {
          mkeys.push(mf + "experts.\{i}." + suffix)
        }
      } else if i == 384 {
        for suffix in ["w1", "w3", "w2"] {
          mkeys.push(mf + "shared_experts." + suffix)
        }
      } else {
        mkeys.push("")
        mkeys.push("")
        mkeys.push("")
      }
    }
    table(mf, mkeys, 5120, 2304)
    let mslices = Array::makei(8, fn(i) { ma + "wo_a.slice.\{i}" })
    table(ma + "wo_a", mslices, 4096, 1024)
    for
      (key, k, n) in [
        ("wq_a", 5120, 1280),
        ("wq_b", 1280, 32768),
        ("wkv", 5120, 512),
        ("wo_b", 8192, 5120),
      ] {
      table(ma + key, [ma + key], k, n)
    }
  }
  if layer < 40 {
    let p = "layers.\{layer}."
    let a = p + "attn."
    let f = p + "ffn."
    let keys = []
    for i in 0..<385 {
      let prefix = if i == 384 {
        f + "shared_experts."
      } else {
        f + "experts.\{i}."
      }
      for suffix in ["w1", "w3", "w2"] {
        keys.push(prefix + suffix)
      }
    }
    table(f, keys, 5120, 2304)
    let slices = Array::makei(8, fn(i) { a + "wo_a.slice.\{i}" })
    table(a + "wo_a", slices, 4096, 1024)
    for
      (key, k, n) in [
        ("wq_a", 5120, 1280),
        ("wq_b", 1280, 32768),
        ("wkv", 5120, 512),
        ("wo_b", 8192, 5120),
      ] {
      table(a + key, [a + key], k, n)
    }
    if index_layer(layer) {
      let name = a + "indexer.wq_b"
      table(name, [name], 1280, 4096)
    }
    if layer == 39 {
      table("head", ["head"], 5120, 129280)
      if g.tp >= 0 {
        table("mtp.0.main_proj", ["mtp.0.main_proj"], 15360, 5120)
        build_mtp_tables(0)
      }
    }
  } else if layer == 40 && g.tp >= 0 {
    build_mtp_tables(1)
    build_mtp_tables(2)
  }
  println("loaded layer=\{layer} bytes=\{span}")
}
