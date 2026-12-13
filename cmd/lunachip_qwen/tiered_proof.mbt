///|
// Offline inverse walks source coordinates independently of the packer's
// traversal. No model/device admission or performance claim is made here.
async fn tiered_model_proof(root_path : String, receipt : String) -> Unit {
  assert_false(@fs.exists(receipt))
  let root = @approved.ApprovedRoot::open_absolute(root_path)
  defer root.close()
  let file = root.open_file(
    @approved.ApprovedRelativeLocator::new("model.safetensors"),
  )
  defer file.close()
  let stamp = file.stamp()
  let limits = @safetensors.HeaderLimits::new(
    max_header_bytes=1048576,
    max_tensor_count=512,
    max_rank=4,
    max_name_length=256,
    max_payload_bytes=2147483648L,
    max_materialized_tensor_bytes=2147483648L,
  )
  let header_bytes = @reader.declared_header_bytes(
    read_range(file, 0L, 8)[:],
    limits~,
  )
  let payload = header_bytes.to_int64() + 8L
  let metadata = @reader.read_header(
    read_range(file, 0L, header_bytes + 8)[:],
    payload_bytes=stamp.byte_count() - payload,
    limits~,
  )
  let counts = Array::make(4, 0L)
  let mut matrices = 0
  let mut original_bytes = 0L
  let mut physical_bytes = 0UL
  fn bits(
    data : BytesView,
    start : Int32,
    bit : Int32,
    width : Int32,
  ) -> UInt32 {
    let mut value = 0U
    for i in 0..<width {
      value = value |
        (((data[start + (bit + i) / 8].to_uint() >> ((bit + i) % 8)) & 1U) << i)
    }
    value
  }
  for ordinal in 0..<metadata.tensor_count() {
    let tensor = metadata.tensor(ordinal).unwrap()
    if tensor.name() == "lm_head.weight" || tensor.shape().length() != 2 {
      continue
    }
    assert_true(tensor.dtype() == BFloat16)
    let rows = tensor.shape()[0].to_int()
    let columns = tensor.shape()[1].to_int()
    let mut first = 0
    while first < rows {
      let descriptor = (rows - first).min(4096)
      let group = @qwen.context16_group_rows(descriptor)
      for g in 0..<(descriptor / group) {
        let offset = (first + g * group).to_int64() * columns.to_int64() * 2L
        let raw = read_range(
          file,
          payload + tensor.data_start() + offset,
          group * columns * 2,
        )
        let packed = @qwen.pack_tiered_group(raw[:], group, columns)
        let bytes = packed.payload()
        let formats = packed.metadata()
        let mut measured = 0UL
        for slot in 0..<formats.length() {
          let (width, base) = @qwen.tiered_format(formats[slot])
          counts[if width == 11 { 3 } else { width - 12 }] += 1L
          measured += (width * 128).to_uint64()
          let mut cursor = 0
          for i in 0..<1024 {
            let code = bits(
              bytes,
              slot * 2048 + (if width == 11 { 128 } else { 0 }),
              i * (if width == 11 { 10 } else { width }),
              if width == 11 {
                10
              } else {
                width
              },
            )
            let exponent = if width == 11 {
              match code >> 8 {
                0U => 120U
                1U => 121U
                2U => {
                  let bit = bits(bytes, slot * 2048, cursor, 1)
                  cursor += 1
                  if bit == 0U {
                    122U
                  } else {
                    119U
                  }
                }
                _ => {
                  let delta = bits(bytes, slot * 2048, cursor, 4)
                  cursor += 4
                  base + delta
                }
              }
            } else {
              base + (code >> 8)
            }
            let restored = (code & 127U) |
              ((code & 128U) << 8) |
              (exponent << 7)
            let row = slot % (group / 16) * 16 + i / 64
            let column = slot / (group / 16) * 64 + i % 64
            let at = (row * columns + column) * 2
            assert_eq(
              restored,
              raw[at].to_uint() | (raw[at + 1].to_uint() << 8),
            )
          }
          if width == 11 {
            assert_true(cursor <= 1024)
            for bit in cursor..<1024 {
              assert_eq(bits(bytes, slot * 2048, bit, 1), 0U)
            }
          }
          for at in (width * 128)..<2048 {
            assert_eq(bytes[slot * 2048 + at], b'\x00')
          }
        }
        assert_eq(measured, packed.physical_bytes())
        original_bytes += raw.length().to_int64()
        physical_bytes += measured
      }
      first += descriptor
    }
    matrices += 1
    println("T11 exact " + tensor.name())
  }
  assert_eq(matrices, 197)
  assert_eq(original_bytes, 1191968768L)
  assert_eq(counts, [154636L, 42358L, 1L, 385021L])
  assert_eq(physical_bytes, 850115968UL)
  assert_true(file.stamp() == stamp)
  @fs.write_file(
    receipt,
    (
      {
        "status": "PASS",
        "schema": "lunaflux.tiered-weights-proof/v1",
        "layout": "tiered-11-adaptive-12-13-14-context16-k256-subtile64/v1",
        "matrices": matrices,
        "original_bytes": original_bytes,
        "physical_payload_bytes": physical_bytes,
        "tile_counts_12_13_14_T11": ToJson::to_json(counts),
        "scope": "Every original matrix BF16 word independently restored from production packed bytes; all padding and unused side bits checked. Read-only checkpoint, tied embedding unchanged. No deployed hardware or throughput claim.",
      } : Json).stringify(indent=2) +
    "\n",
    create_mode=CreateNew,
  )
  println("T11_FULL_MODEL_EXACT_PASS")
}
