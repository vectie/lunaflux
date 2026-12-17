///|
/// Index named tensor extents once. Reuse the service's safetensors inspector
/// and root capabilities, never a filename or offset supplied by a client.
priv struct DraftWeights {
  files : Array[@approved_fs.ApprovedFile]
  offsets : Map[
    String,
    (Int32, Int64, @streaming.StreamingSafetensorsTensorMetadata),
  ]
  buf : FixedArray[Byte]
}

///|
fn DraftWeights::new() -> Self {
  { files: [], offsets: {}, buf: FixedArray::make(1048576, b'\x00'), }
}

///|
fn DraftWeights::close(self : Self) -> Unit raise {
  while self.files.last() is Some(file) {
    file.close()
    ignore(self.files.pop())
  }
  self.offsets.clear()
}

///|
fn DraftWeights::index(
  self : Self,
  root : @approved_fs.ApprovedRoot,
  inputs : ArrayView[@streaming.StreamingSafetensorsShardInput],
  inspection : @streaming.StreamingSafetensorsInspection,
  strategy : String,
) -> Unit raise {
  for i, shard in inputs {
    let meta = inspection.shard(i).unwrap()
    let before = self.files.length()
    for j in 0..<meta.tensor_count() {
      let t = meta.tensor(j).unwrap()
      let name = t.name()
      if strategy == "dflash2" ||
        name == "lm_head.weight" ||
        (
          strategy == "mtp" &&
          name.has_prefix("model.language_model.layers.45.")
        ) {
        if before == self.files.length() {
          let file = root.open_file(shard.locator())
          self.files.push(file)
          guard file.stamp().byte_count() == meta.file_byte_count() else {
            fail("draft shard changed")
          }
        }
        guard !self.offsets.contains(name) else {
          fail("duplicate draft tensor")
        }
        self.offsets[name] = (before, meta.payload_offset() + t.data_start(), t)
      }
    }
  }
}

///|
fn DraftWeights::flash(
  self : Self,
  kernels : @approved_fs.ApprovedRoot,
) -> Unit raise {
  let shard = @streaming.StreamingSafetensorsShardInput::new(
    locator=@approved_fs.ApprovedRelativeLocator::new("dflash2.safetensors"),
    expected_digest=@streaming.StreamingSafetensorsFileDigest::from_sha256(
      "b33c03475ba7322cf398828f2d8d1be376df30dc05c6b40c28c8ea8da23e410b",
    ),
  )
  let inspection = @streaming.inspect_shards(
    kernels,
    [shard],
    dtype_specs=[@streaming.StreamingSafetensorsDTypeSpec::bfloat16()],
    limits=checkpoint_limits(2342169800L),
  )
  self.index(kernels, [shard], inspection, "dflash2")
}

///|
fn DraftWeights::copy(
  self : Self,
  context : @device.Context,
  name : String,
  dtype : String,
  shape : ArrayView[Int64],
  dest : @device.Allocation,
  offset : Int64,
  upper_half~ : Bool = false,
) -> Unit raise {
  guard self.offsets.get(name) is Some((index, base, t)) &&
    t.dtype().tag() == dtype &&
    t.shape().length() == shape.length() else {
    fail("missing draft tensor or incompatible type \{name}")
  }
  for i, n in shape {
    guard t.shape()[i] == n else { fail("incompatible draft shape \{name}") }
  }
  let skip = if upper_half { t.byte_count() / 2L } else { 0L }
  let length = t.byte_count() - skip
  guard offset >= 0L && dest.byte_count() - offset >= length else {
    fail("draft weight extent")
  }
  let mut done = 0L
  while done < length {
    let n = (length - done).min(self.buf.length().to_int64())
    self.files[index].read_exactly_at(
      self.buf,
      destination_offset=0,
      byte_count=n.to_int(),
      position=base + skip + done,
    )
    context.copy_from_fixed_host(dest, self.buf, 0L, offset + done, n)
    done += n
  }
}

///|
fn ProposalHead::weight(
  self : Self,
  w : DraftWeights,
  name : String,
  shape : ArrayView[Int64],
  dtype~ : String = "BF16",
) -> @device.Allocation raise {
  let bytes = shape.fold(init=if dtype == "BF16" { 2L } else { 4L }, (s, n) => {
    s * n
  })
  let a = self.alloc(bytes)
  w.copy(self.context, name, dtype, shape, a, 0L)
  a
}

///|
fn ProposalHead::expert_bank(
  self : Self,
  w : DraftWeights,
) -> (@device.Allocation, @device.Allocation, @device.Allocation) raise {
  let packed = self.alloc(864L * 4194304L)
  let scales = self.alloc(864L * 524288L)
  let global = self.alloc(864L * 4L)
  for e in 0..<288 {
    for p, op in ["down", "gate", "up"] {
      let n = if p == 0 { 4096L } else { 2048L }
      let k = if p == 0 { 2048L } else { 4096L }
      let i = (3 * e + p).to_int64()
      let name = "model.language_model.layers.45.mlp.experts.\{e}.\{op}_proj.weight"
      w.copy(self.context, name, "U8", [n, k / 2L], packed, i * 4194304L)
      w.copy(
        self.context,
        name + "_scale",
        "F8_E4M3",
        [n, k / 16L],
        scales,
        i * 524288L,
      )
      w.copy(self.context, name + "_scale_2", "F32", [], global, i * 4L)
    }
  }
  (packed, scales, global)
}
