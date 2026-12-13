///|
test "adaptive plan sparse map exact pairing limits and explicit invalid source" {
  let raw = Bytes::from_array(
    Array::makei(1024 * 1024 * 2, i => {
      if i % 2 == 0 {
        b'\x80'
      } else {
        b'\x3c'
      }
    })[:],
  )
  let first = AdaptiveWeightGroup::new(0UL, 1024, 1024, raw[:])
  let second = AdaptiveWeightGroup::new(2097152UL, 1024, 1024, raw[:])
  let short = AdaptiveWeightGroup::new(4194304UL, 64, 1024, raw[:131072])
  let plan = AdaptiveWeightPlan::new([short, second, first])
  assert_eq(plan.metadata_read_bytes(), 2560UL)
  assert_eq(plan.metadata().length(), 1048576)
  for tag in plan.metadata()[:2112] {
    ignore(adaptive_format(tag))
  }
  assert_eq(plan.metadata()[2112], b'\xff')
  assert_eq(
    plan.pack(0UL, 1024, 1024, raw[:]),
    pack_adaptive_group(raw[:], 1024, 1024).payload,
  )
  for
    groups in [
      [],
      [first, first],
      [first, AdaptiveWeightGroup::new(2048UL, 1024, 1024, raw[:])],
    ] {
    try AdaptiveWeightPlan::new(groups[:]) catch {
      InvalidChunk => ()
      _ => fail("wrong error")
    } noraise {
      _ => fail("overlap or empty admitted")
    }
  }
  for address in [1024UL, 0x7ff00000UL, 0x7fef0000UL] {
    try AdaptiveWeightGroup::new(address, 64, 1024, raw[:131072]) catch {
      InvalidChunk => ()
      _ => fail("wrong error")
    } noraise {
      _ => fail("map overlap or alignment admitted")
    }
  }
  let changed = raw.to_array()
  changed[1] = b'\x2a'
  try plan.pack(0UL, 1024, 1024, Bytes::from_array(changed[:])[:]) catch {
    InvalidChunk => ()
    _ => fail("wrong error")
  } noraise {
    _ => fail("incompatible prepared metadata silently reused")
  }
  let device = @device.parse_contract(
    (
      {
        "schema": "lunachip.pblaze3-device/v1",
        "target": "pblaze3-2gib",
        "control_abi": 65537,
        "device_id": 1346515760,
        "ddr_bytes": "2147483648",
        "descriptor_words": 16,
        "program_descriptors": 2048,
        "scratch_words": 32768,
        "vector_limit": 4096,
        "matrix_k_multiple": 64,
        "matrix_alignment_bytes": 128,
        "numeric_profile": "qwen-layer-ordered-fp32-approx-v1",
        "weight_layout": "bf16-row-major-or-packed16-v1",
      } : Json).stringify(),
  )
  let matrix = @device.Instruction::bf16_gemv(
    device,
    8192,
    0,
    0UL,
    2112,
    1024,
    lossless_e14=true,
    context16=true,
    contiguous_weights=true,
    subtile_weights=true,
  )
  let marker = @device.Instruction::binary(Add, 12000, 11000, 11500, 64)
  let result = adaptive_program_ops(device, [marker, matrix, marker], plan)
  assert_eq(result.length(), 4)
  assert_eq(result[0].words(), marker.words())
  assert_eq(result[3].words(), marker.words())
  assert_eq(result[1].words()[4], 2048U)
  assert_eq(result[2].words()[4], 64U)
  assert_eq(result[1].words()[8], 0U)
  assert_eq(result[2].words()[8], 4194304U)
  assert_eq(result[2].words()[1], 10240U)
  for op in result[1:3] {
    assert_eq(op.words()[10], 8U)
  }
  let separate = @device.Instruction::bf16_gemv(
    device,
    8192,
    0,
    0UL,
    1024,
    1024,
    lossless_e14=true,
    context16=true,
    contiguous_weights=true,
    subtile_weights=true,
  )
  assert_eq(
    adaptive_program_ops(device, [separate, separate], plan).length(),
    2,
  )
}
