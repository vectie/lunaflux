///|
fn region(
  file : @root.ApprovedFile,
  start : Int64,
  count : Int32,
) -> Bytes raise {
  let b = FixedArray::make(count, b'\x00')
  file.read_exactly_at(
    b,
    destination_offset=0,
    byte_count=count,
    position=start,
  )
  Bytes::from_array(b[:])
}

///|
fn read_tensor(
  f : @root.ApprovedFile,
  h : Json,
  start : Int64,
  name : String,
  size : Int32,
) -> Bytes raise {
  guard h is Object(map) &&
    map.get(name)
    is Some({ "data_offsets": [Number(lo, ..), Number(hi, ..)], .. }) &&
    hi - lo == size.to_double() else {
    fail("unexpected tensor: " + name)
  }
  region(f, start + lo.to_int64(), size)
}

///|
fn expand(scales : Bytes) -> Bytes {
  let buf = @buffer.Buffer()
  for i in 0..<(scales.length() / 2) {
    buf.write_float_le(Float::from_double(fp16(u16(scales, 2 * i))))
  }
  buf.to_bytes()
}

///|
fn trial(
  ctx : @device.Context,
  stream : @device.Stream,
  image : Bytes,
  args : @device.KernelArguments,
  out : @device.Allocation,
  expected : Array[Double],
  label : String,
  iteration : Int32,
  rows : Int32,
) -> Unit raise {
  let m = ctx.load_module(image)
  defer m.close()
  let fn_ = m.load_function(b"lf_mul1")
  defer fn_.close()
  let shape = @device.KernelLaunchDimensions::new(
    grid_x=18,
    grid_y=1,
    grid_z=1,
    block_x=128,
    block_y=1,
    block_z=1,
    shared_memory_bytes=0,
  )
  let clear = Bytes::make(2304 * 2 * 4, b'\x55')
  out.copy_from_host(clear, 0L, 0L, out.byte_count())
  fn_.launch_synchronous(shape, args, stream)
  let iterations = 16
  let begin = @env.now()
  for _ in 0..<iterations {
    fn_.launch_synchronous(shape, args, stream)
  }
  let ms = @env.now() - begin
  let b = out.copy_to_host(0L, out.byte_count())
  let mut worst = 0.0
  let mut diff2 = 0.0
  let mut norm = 0.0
  for i in 0..<(2304 * rows) {
    let v = bf16(b, i)
    let error = (v - expected[i % 2304]).abs()
    guard error < 1.0e12 else { fail("non-finite output") }
    if error > worst {
      worst = error
    }
    diff2 += error * error
    norm += expected[i % 2304] * expected[i % 2304]
  }
  guard b[rows * 4608:] == clear[rows * 4608:] && norm > 0.0 else {
    fail("invalid live rows")
  }
  let rel = (diff2 / norm).sqrt()
  println(
    "\{label} trial=\{iteration} rows=\{rows} elapsed_ms=\{ms} launches=\{iterations} maxabs=\{worst} relative_l2=\{rel}",
  )
  if label == "new" && rel > 0.003 {
    fail("exceeds BF16 tolerance")
  }
}

///|
async fn main {
  match @env.args() {
    [_, "export-tp2", gate, down] =>
      for (path, k, n) in [(gate, 5120, 1152), (down, 1152, 5120)] {
        @fs.write_file(
          path,
          @source.exl3_mul1_gemv_source(
            symbol="lf_mul1",
            rows=1,
            hidden=k,
            output_dim=n,
          ),
          create_mode=CreateNew,
        )
      }
    [_, "rank", "0" | "1" as r, src, gate, down, path] => {
      let sample = expert_sample(src)
      let result = run_rank(
        sample,
        if r == "0" {
          0
        } else {
          1
        },
        @fs.read_file(gate).binary(),
        @fs.read_file(down).binary(),
      )
      @fs.write_file(path, result, create_mode=CreateNew)
    }
    [_, "join", src, a, b] =>
      join_ranks(
        expert_sample(src),
        @fs.read_file(a).binary(),
        @fs.read_file(b).binary(),
      )
    [_, "export" | "export-half" as mode, path] =>
      @fs.write_file(
        path,
        @source.exl3_mul1_gemv_source(
          symbol="lf_mul1",
          rows=4,
          hidden=5120,
          output_dim=2304,
          trellis_words_u16=if mode == "export" { 48 } else { 40 },
        ),
        create_mode=CreateNew,
      )
    [_, "oracle", path] => oracle(@fs.read_file(path).binary())
    [_, "pair" | "half" as mode, src, baseline, updated] => {
      let root = @root.ApprovedRoot::open_absolute(src)
      defer root.close()
      let half = mode == "half"
      let f = root.open_file(
        @root.ApprovedRelativeLocator::new(
          if half {
            "model-00022-of-00041.safetensors"
          } else {
            "model-00001-of-00041.safetensors"
          },
        ),
      )
      defer f.close()
      let size = u32(region(f, 0L, 8), 0)
      guard size > 0 && size < 33554432 else { fail("invalid header") }
      let h = @json.parse(@utf8.decode(region(f, 8L, size)))
      let start = size.to_int64() + 8L
      let name = if half {
        "layers.21.ffn.experts.10.w1."
      } else {
        "layers.0.ffn.experts.10.w1."
      }
      let w = read_tensor(
        f,
        h,
        start,
        name + "trellis",
        if half {
          3686400
        } else {
          4423680
        },
      )
      let su = read_tensor(f, h, start, name + "suh", 10240)
      let sv = read_tensor(f, h, start, name + "svh", 4608)
      guard read_tensor(f, h, start, name + "mul1", 4) == b"\x2d\xd1\xdc\x83" else {
        fail("unexpected format")
      }
      let emb = root.open_file(
        @root.ApprovedRelativeLocator::new("model-00001-of-00041.safetensors"),
      )
      defer emb.close()
      let n = u32(region(emb, 0L, 8), 0)
      guard n > 0 &&
        n < 33554432 &&
        @json.parse(@utf8.decode(region(emb, 8L, n)))
        is { "embed.weight": { "data_offsets": [0, 1323827200], .. }, .. } else {
        fail("embedding shape")
      }
      let x = region(emb, n.to_int64() + 8L, 10240)
      let expected = reference(x, w, su, sv)
      let old = @fs.read_file(baseline).binary()
      let fresh = @fs.read_file(updated).binary()
      let ctx = @device.open_context(0)
      defer ctx.close()
      let stream = ctx.create_stream()
      defer stream.close()
      let data = @buffer.Buffer()
      for _ in 0..<4 {
        data.write_bytesview(x)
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
          Bytes::make(16, b'\x00'),
          data.to_bytes(),
          w,
          expand(su),
          expand(sv),
          Bytes::make(2304 * 4 * 2, b'\x00'),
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
      let kernel_args = @device.KernelArguments::new(args[:])
      for i, rows in [1, 2, 3, 4, 1] {
        let counts = @buffer.Buffer()
        counts.write_int_le(rows)
        allocations[0].copy_from_host(counts.to_bytes(), 0L, 12L, 4L)
        for j in 0..<2 {
          let before = (i + j) % 2 == 0
          // The legacy kernel assumes three bits and would overread this matrix.
          if before && half {
            continue
          }
          trial(
            ctx,
            stream,
            if before {
              old
            } else {
              fresh
            },
            kernel_args,
            allocations[5],
            expected,
            if before {
              "old"
            } else {
              "new"
            },
            i,
            rows,
          )
        }
      }
    }
    _ =>
      fail(
        "export|export-half CUDA | oracle FIXTURE | pair|half SHARD_DIR OLD_CUBIN NEW_CUBIN | export-tp2 GATE DOWN | rank 0|1 SHARD_DIR GATE DOWN OUTPUT | join SHARD_DIR RANK0 RANK1",
      )
  }
}
