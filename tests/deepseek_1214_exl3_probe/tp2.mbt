///|
/// One real three-bit expert from the first shard. Only the diagnostic
/// reads full matrices on both hosts for comparison. The rank-local GPU
/// inputs are always sliced before device upload.
priv struct Matrix {
  packed : Bytes
  suh : Bytes
  svh : Bytes
}

///|
priv struct Sample {
  input : Bytes
  gate : Matrix
  up : Matrix
  down : Matrix
}

///|
fn expert_sample(src : String) -> Sample raise {
  let root = @root.ApprovedRoot::open_absolute(src)
  defer root.close()
  let f = root.open_file(
    @root.ApprovedRelativeLocator::new("model-00001-of-00041.safetensors"),
  )
  defer f.close()
  let n = u32(region(f, 0L, 8), 0)
  guard n > 0 && n < 33554432 else { fail("header size") }
  let header = @json.parse(@utf8.decode(region(f, 8L, n)))
  guard header
    is { "embed.weight": { "data_offsets": [0, 1323827200], .. }, .. } else {
    fail("embedding layout")
  }
  let start = 8L + n.to_int64()
  fn load(name : String, k : Int32, m : Int32) -> Matrix raise {
    let key = "layers.0.ffn.experts.10." + name + "."
    guard read_tensor(f, header, start, key + "mul1", 4) == b"\x2d\xd1\xdc\x83" else {
      fail("mul1")
    }
    {
      packed: read_tensor(f, header, start, key + "trellis", k * m * 3 / 8),
      suh: read_tensor(f, header, start, key + "suh", k * 2),
      svh: read_tensor(f, header, start, key + "svh", m * 2),
    }
  }
  {
    input: region(f, start, 10240),
    gate: load("w1", 5120, 2304),
    up: load("w3", 5120, 2304),
    down: load("w2", 2304, 5120),
  }
}

///|
fn Matrix::part(self : Matrix, rank : Int32) -> Matrix raise {
  let s = @model.expert_slice(
    self.suh.length() / 2,
    self.svh.length() / 2,
    48,
    rank,
  )
  let w = @buffer.Buffer()
  for i in 0..<s.count {
    let offset = s.start + i * s.stride
    w.write_bytesview(self.packed[offset:offset + s.length])
  }
  {
    packed: w.to_bytes(),
    suh: self.suh[s.suh_start:s.suh_start + 2 * s.k].to_owned(),
    svh: self.svh[s.svh_start:s.svh_start + 2 * s.n].to_owned(),
  }
}

///|
fn Matrix::gpu(
  self : Matrix,
  ctx : @device.Context,
  stream : @device.Stream,
  image : Bytes,
  input : Bytes,
) -> Bytes raise {
  guard input.length() == self.suh.length() else { fail("wrong input width") }
  let m = ctx.load_module(image)
  defer m.close()
  let f = m.load_function(b"lf_mul1")
  defer f.close()
  let shape = @device.KernelLaunchDimensions::new(
    grid_x=self.svh.length() / 256,
    grid_y=1,
    grid_z=1,
    block_x=128,
    block_y=1,
    block_z=1,
    shared_memory_bytes=0,
  )
  let counts = @buffer.Buffer()
  for v in [0, 0, 0, 1] {
    counts.write_int_le(v)
  }
  let allocations : Array[@device.Allocation] = []
  defer (for a in allocations {
    a.close() catch {
      _ => ()
    }
  })
  let args = []
  for
    bytes in [
      counts.to_bytes(),
      input,
      self.packed,
      expand(self.suh),
      expand(self.svh),
      Bytes::make(self.svh.length(), b'\xff'),
    ] {
    let n = bytes.length().to_int64()
    let a = ctx.allocate(n)
    allocations.push(a)
    a.copy_from_host(bytes, 0L, 0L, n)
    args.push(
      @device.KernelArgument::device_region(
        a,
        offset=0L,
        byte_count=n,
        alignment=4L,
      ),
    )
  }
  f.launch_synchronous(shape, @device.KernelArguments::new(args[:]), stream)
  allocations[5].copy_to_host(0L, self.svh.length().to_int64())
}

///|
/// The projection outputs have already been rounded to BF16. The activation
/// is intentionally on the host for this isolated split check.
fn activation(gate : Bytes, up : Bytes) -> Bytes {
  let out = @buffer.Buffer()
  for i in 0..<(gate.length() / 2) {
    let g = bf16(gate, i).min(10.0)
    let u = bf16(up, i).min(10.0).max(-10.0)
    let x = Float::from_double(g * u / (1.0 + @math.exp(-g))).reinterpret_as_uint()
    let rounded = (x + 0x7fffU + ((x >> 16) & 1U)) >> 16
    out.write_byte((rounded & 255U).to_byte())
    out.write_byte((rounded >> 8).to_byte())
  }
  out.to_bytes()
}

///|
fn run_rank(
  sample : Sample,
  rank : Int32,
  gate : Bytes,
  down : Bytes,
) -> Bytes raise {
  let ctx = @device.open_context(0)
  defer ctx.close()
  let stream = ctx.create_stream()
  defer stream.close()
  let g = sample.gate.part(rank).gpu(ctx, stream, gate, sample.input)
  let u = sample.up.part(rank).gpu(ctx, stream, gate, sample.input)
  let d = sample.down.part(rank).gpu(ctx, stream, down, activation(g, u))
  let record = @buffer.Buffer()
  record.write_int_le(rank)
  for output in [g, u, d] {
    record.write_bytesview(output)
  }
  println(
    "rank=\{rank} gate=\{g.length()/2} up=\{u.length()/2} down=\{d.length()/2}",
  )
  record.to_bytes()
}

///|
fn Matrix::compare(
  self : Matrix,
  input : Bytes,
  actual : Array[Double],
  name : String,
) -> Unit raise {
  let expected = reference(input, self.packed, self.suh, self.svh)
  guard actual.length() == expected.length() else { fail("rank coverage") }
  let mut diff = 0.0
  let mut norm = 0.0
  for i, y in expected {
    let error = y - actual[i]
    diff += error * error
    norm += y * y
  }
  let rel = (diff / norm).sqrt()
  println("projection=\{name} outputs=\{actual.length()} relative_l2=\{rel}")
  guard norm > 0.0 && rel <= 0.003 else {
    fail("TP2 result outside BF16 tolerance")
  }
}

///|
fn join_ranks(sample : Sample, a : Bytes, b : Bytes) -> Unit raise {
  let tag = 4
  let half = sample.gate.svh.length() / 2
  let down = tag + 2 * half
  let size = down + sample.down.svh.length()
  guard a.length() == size &&
    b.length() == size &&
    u32(a, 0) == 0 &&
    u32(b, 0) == 1 else {
    fail("expected distinct, ordered, complete rank records")
  }
  fn concat(start : Int32) -> Bytes {
    let buf = @buffer.Buffer()
    for r in [a, b] {
      buf.write_bytesview(r[start:start + half])
    }
    buf.to_bytes()
  }
  let gate = concat(tag)
  let up = concat(tag + half)
  sample.gate.compare(
    sample.input,
    Array::makei(gate.length() / 2, i => bf16(gate, i)),
    "w1",
  )
  sample.up.compare(
    sample.input,
    Array::makei(up.length() / 2, i => bf16(up, i)),
    "w3",
  )
  // Use the same rounded activation for the full scalar and both GPU parts,
  // so the down comparison isolates the split and reduction.
  let sum = Array::makei(sample.down.svh.length() / 2, i => {
    bf16(a, down / 2 + i) + bf16(b, down / 2 + i)
  })
  sample.down.compare(activation(gate, up), sum, "w2")
}
