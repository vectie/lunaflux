///|
// Offline evidence only; this command never enters resident token timing.
async fn context16_model_proof(
  root_path : String,
  receipt : String,
  contiguous~ : Bool = false,
  subtile~ : Bool = false,
  paired_e13~ : Bool = false,
) -> Unit {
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
  let hash = @crypto.SHA256::new()
  let mut at = 0L
  while at < stamp.byte_count() {
    let count = (stamp.byte_count() - at).min(1048576L).to_int()
    hash.update(read_range(file, at, count))
    at += count.to_int64()
  }
  let mut matrices = 0
  let mut bytes = 0L
  let mut physical = 0L
  let mut e13_groups = 0
  let mut e14_groups = 0
  for ordinal in 0..<metadata.tensor_count() {
    let tensor = metadata.tensor(ordinal).unwrap()
    // Qwen's published device schema ties the output projection to embedding
    // tensor zero; the checkpoint's redundant lm_head copy is not transferred.
    if tensor.name() == "lm_head.weight" {
      continue
    }
    if tensor.shape().length() != 2 {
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
        let encoding = if paired_e13 {
          @qwen.admit_paired_group(raw[:], group, columns)
        } else {
          @qwen.PairedEncoding::E14
        }
        let paired = encoding == @qwen.PairedEncoding::E13
        if paired {
          e13_groups += 1
        } else {
          e14_groups += 1
        }
        let packed = if paired_e13 {
          @qwen.pack_paired_group(raw[:], group, columns, encoding)
        } else {
          @qwen.pack_context16_group(
            raw[:],
            group,
            columns,
            contiguous~,
            subtile~,
          )
        }
        let slot_bytes = if paired { 2048 } else { 1024 }
        let payload_bytes = if paired { 1664 } else { 896 }
        let code_bits = if paired { 13 } else { 14 }
        // Independent logical-to-physical inverse of the encoder's traversal.
        for row in 0..<group {
          for column in 0..<columns {
            let physical_row = row / 2 +
              (if column >= columns / 2 { group / 2 } else { 0 })
            let physical_column = column % (columns / 2) / 256 * 512 +
              row % 2 * 256 +
              column % 256
            let slot = if paired {
              column / 64 * (group / 16) + row / 16
            } else if subtile {
              column / 64 * (group / 8) + row / 8
            } else if contiguous {
              column / 256 * (group / 2) + row / 2
            } else {
              (physical_row * columns + physical_column) / 512
            }
            let bit = (if paired {
                row % 16 * 64 + column % 64
              } else if subtile {
                row % 8 * 64 + column % 64
              } else {
                physical_column % 512
              }) *
              code_bits
            let j = slot * slot_bytes + bit / 8
            let code = (
                (
                  packed[j].to_uint() |
                  (packed[j + 1].to_uint() << 8) |
                  (packed[j + 2].to_uint() << 16)
                ) >>
                (bit % 8)
              ) &
              (if paired { 8191U } else { 16383U })
            let restored = (code & 127U) |
              (((code >> 8) + (if paired { 96U } else { 80U })) << 7) |
              ((code & 128U) << 8)
            let i = (row * columns + column) * 2
            assert_eq(restored, raw[i].to_uint() | (raw[i + 1].to_uint() << 8))
          }
        }
        for slot in 0..<(packed.length() / slot_bytes) {
          assert_true(
            packed[slot * slot_bytes + payload_bytes:(slot + 1) * slot_bytes]
            .iter()
            .all(x => x == b'\x00'),
          )
        }
        bytes += raw.length().to_int64()
        physical += raw.length().to_int64() /
          slot_bytes.to_int64() *
          payload_bytes.to_int64()
      }
      first += descriptor
    }
    matrices += 1
    println("E142 exact \{tensor.name()} \{rows}x\{columns}")
  }
  assert_eq(matrices, 197)
  assert_eq(bytes, 1191968768L)
  assert_true(file.stamp() == stamp)
  @fs.write_file(
    receipt,
    (
      {
        "schema": "lunaflux.e142-model-proof/v1",
        "status": "PASS",
        "encoding": if paired_e13 {
          "e13-e14-context16-k256-subtile64/v1"
        } else if subtile {
          "e14-context16-k256-subtile64/v1"
        } else if contiguous {
          "e14-context16-k256-contiguous/v1"
        } else {
          "e14-context16-k256-pair-half/v1"
        },
        "contiguous_weights": contiguous,
        "subtile_weights": subtile,
        "matrices": Json(matrices),
        "original_bytes": Json(bytes),
        "physical_payload_bytes": Json(physical),
        "E13_groups": e13_groups,
        "E14_groups": e14_groups,
        "model_sha256": @crypto.bytes_to_hex_string(hash.finalize()),
        "scope": "Production E142 packer, all matrix BF16 words independently mapped, decoded and compared; canonical padding. Offline, no board or performance claim.",
      } : Json).stringify(indent=2) +
    "\n",
    create_mode=CreateNew,
  )
  println(
    if paired_e13 {
      "E13_FULL_MODEL_EXACT_PASS matrices=197 bytes=1191968768"
    } else if subtile {
      "E144_FULL_MODEL_EXACT_PASS matrices=197 bytes=1191968768"
    } else if contiguous {
      "E143_FULL_MODEL_EXACT_PASS matrices=197 bytes=1191968768"
    } else {
      "E142_FULL_MODEL_EXACT_PASS matrices=197 bytes=1191968768"
    },
  )
}
