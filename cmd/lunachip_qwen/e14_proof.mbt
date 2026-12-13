///|
// Explicit, offline qualification command. It never enters token execution or
// hashes/reads a checkpoint in a steady-state request path.
async fn e14_model_proof(
  root_path : String,
  manifest : String,
  receipt : String,
) -> Unit {
  assert_false(@fs.exists(receipt))
  let root = @approved.ApprovedRoot::open_absolute(root_path)
  defer root.close()
  let file = root.open_file(
    @approved.ApprovedRelativeLocator::new("model.safetensors"),
  )
  defer file.close()
  let stamp = file.stamp()
  let manifest_bytes = @fs.read_file(manifest).binary()
  guard @json.parse(@fs.read_file(manifest).text())
    is { "weights": Array(weights), .. } else {
    fail("full Qwen diagnostic weight manifest required")
  }
  fn number(x : Json) -> Int64 raise {
    match x {
      String(s) => @string.parse_int64(s)
      Number(n, ..) => n.to_int64()
      _ => fail("integer")
    }
  }
  let hash = @crypto.SHA256::new()
  let mut offset = 0L
  while offset < stamp.byte_count() {
    let n = (stamp.byte_count() - offset).min(1048576L).to_int()
    hash.update(read_range(file, offset, n))
    offset += n.to_int64()
  }
  let seen : Map[Int64, Bool] = Map([])
  let mut bytes = 0L
  for entry in weights {
    if entry
      is {
        "source_file_offset": start,
        "source_bytes": count,
        "ddr_address": address,
        ..
      } {
      let start = number(start)
      let count = number(count)
      if count < 2097152L {
        continue
      }
      assert_true(
        start >= 0L &&
        count % 1024L == 0L &&
        start + count <= stamp.byte_count(),
      )
      assert_eq(number(address) % 1024L, 0L)
      assert_false(seen.contains(start))
      seen[start] = true
      let mut offset = 0L
      while offset < count {
        let n = (count - offset).min(1048576L).to_int()
        let raw = read_range(file, start + offset, n)
        let packed = @qwen.pack_e14_slots(raw[:])
        for i in 0..<(n / 2) {
          let bit = i % 512 * 14
          let j = i / 512 * 1024 + bit / 8
          let code = (
              (
                packed[j].to_uint() |
                (packed[j + 1].to_uint() << 8) |
                (packed[j + 2].to_uint() << 16)
              ) >>
              (bit % 8)
            ) &
            16383U
          let restored = (code & 127U) |
            (((code >> 8) + 80U) << 7) |
            ((code & 128U) << 8)
          let original = raw[2 * i].to_uint() | (raw[2 * i + 1].to_uint() << 8)
          assert_eq(restored, original)
        }
        for slot in 0..<(n / 1024) {
          assert_true(
            packed[slot * 1024 + 896:(slot + 1) * 1024]
            .iter()
            .all(x => x == b'\x00'),
          )
        }
        offset += n.to_int64()
        bytes += n.to_int64()
      }
    }
  }
  assert_eq(seen.length(), 197)
  assert_eq(bytes, 1191968768L)
  assert_true(file.stamp() == stamp)
  let result : Json = {
    "schema": "lunaflux.e141-model-proof/v1",
    "status": "PASS",
    "encoding": "e14-80-143-slot1024/v1",
    "matrices": 197,
    "original_bytes": Json(bytes),
    "physical_payload_bytes": Json(bytes / 8L * 7L),
    "model_sha256": @crypto.bytes_to_hex_string(hash.finalize()),
    "manifest_sha256": @crypto.bytes_to_hex_string(
      @crypto.sha256(manifest_bytes),
    ),
    "scope": "Actual production startup encoder; every matrix BF16 word independently decoded and compared, canonical padding checked. Offline only, no physical/logit/performance claim.",
  }
  @fs.write_file(
    receipt,
    result.stringify(indent=2) + "\n",
    create_mode=CreateNew,
  )
  println("E141_FULL_MODEL_EXACT_PASS matrices=197 bytes=1191968768")
}
