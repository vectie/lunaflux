///|
// Offline qualification of the production encoder. No runtime capability,
// deployment, model hashing or performance result is asserted by this command.
async fn adaptive_model_proof(root_path : String, receipt : String) -> Unit {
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
  let mut matrices = 0
  let mut original_bytes = 0L
  let mut physical_bytes = 0UL
  let counts = Array::make(3, 0L)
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
        let packed = @qwen.pack_adaptive_group(raw[:], group, columns)
        let bytes = packed.payload()
        let formats = packed.metadata()
        let mut measured = 0UL
        for slot in 0..<formats.length() {
          let (width, _) = @qwen.adaptive_format(formats[slot])
          counts[width - 12] += 1L
          measured += (width * 128).to_uint64()
          for i in (width * 128)..<2048 {
            assert_eq(bytes[slot * 2048 + i], b'\x00')
          }
        }
        assert_eq(measured, packed.physical_bytes())
        // Independent logical-to-physical random-access inverse.
        for row in 0..<group {
          for column in 0..<columns {
            let slot = column / 64 * (group / 16) + row / 16
            let (width, base) = @qwen.adaptive_format(formats[slot])
            let bit = (row % 16 * 64 + column % 64) * width
            let at = slot * 2048 + bit / 8
            let code = (
                (
                  bytes[at].to_uint() |
                  (bytes[at + 1].to_uint() << 8) |
                  (bytes[at + 2].to_uint() << 16)
                ) >>
                (bit % 8)
              ) &
              ((1U << width) - 1U)
            let word = (code & 127U) |
              ((code & 128U) << 8) |
              ((base + (code >> 8)) << 7)
            let src = (row * columns + column) * 2
            assert_eq(word, raw[src].to_uint() | (raw[src + 1].to_uint() << 8))
          }
        }
        original_bytes += raw.length().to_int64()
        physical_bytes += measured
      }
      first += descriptor
    }
    matrices += 1
    println("ADAPTIVE exact \{tensor.name()} \{rows}x\{columns}")
  }
  assert_eq(matrices, 197)
  assert_eq(original_bytes, 1191968768L)
  assert_true(file.stamp() == stamp)
  let slots = counts[0] + counts[1] + counts[2]
  @fs.write_file(
    receipt,
    (
      {
        "status": "PASS",
        "schema": "lunaflux.adaptive-weights-proof/v1",
        "layout": "adaptive-12-13-14-context16-k256-subtile64/v1",
        "matrices": matrices,
        "original_bytes": original_bytes,
        "physical_payload_bytes": physical_bytes,
        "metadata_bytes": slots,
        "tile_counts_12_13_14": ToJson::to_json(counts),
        "ideal_payload_plus_dense_map_bytes": physical_bytes +
        slots.reinterpret_as_uint64(),
        "scope": "Production packer, every original matrix word independently restored and compared, all padding checked. Original checkpoint is read-only; redundant lm_head follows tied embedding semantics. No physical hardware or throughput result; actual metadata request alignment/overfetch must be included in board accounting.",
      } : Json).stringify(indent=2) +
    "\n",
    create_mode=CreateNew,
  )
  println("ADAPTIVE_FULL_MODEL_EXACT_PASS matrices=197 bytes=1191968768")
}
