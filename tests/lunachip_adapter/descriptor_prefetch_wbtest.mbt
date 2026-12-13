///|
test "DPF1 changes only tails of eligible adjacent matrices after final chunking" {
  let device = @device.parse_contract(contract_text())
  fn matrix(
    rows : Int32,
    columns : Int32,
    address : UInt64,
  ) -> @device.Instruction raise {
    @device.Instruction::bf16_gemv(
      device,
      8192,
      0,
      address,
      rows,
      columns,
      lossless_e14=true,
      context16=true,
      contiguous_weights=true,
      subtile_weights=true,
      adaptive_weights=true,
    )
  }
  let a = matrix(2048, 1024, 0UL)
  let b = matrix(1024, 1024, 0x400000UL)
  let c = matrix(1024, 2048, 0x800000UL)
  let short = matrix(64, 1024, 0xc00000UL)
  let store = @device.Instruction::store(device, 8192, 0x20000000UL, 1024)
  let ops = [a, b, c, c, short, a, store, b]
  let original = @device.PreparedProgram::new(ops)
  let hinted = original.with_descriptor_prefetch()
  assert_eq(hinted.descriptor_prefetch_count(), 2)
  assert_eq(hinted.chunk_count(), original.chunk_count())
  assert_true(
    hinted.descriptor_fetch_plan() == original.descriptor_fetch_plan(),
  )
  let old = original.chunk(0).unwrap()
  let next = hinted.chunk(0).unwrap()
  for pc in 0..<=ops.length() {
    for byte in 0..<64 {
      if (pc == 0 || pc == 2) && byte >= 44 {
        continue
      }
      assert_eq(next[pc * 64 + byte], old[pc * 64 + byte])
    }
  }
  for
    (pc, n, k, address) in [
      (0, 1024U, 1024U, 0x400000U),
      (2, 1024U, 2048U, 0x800000U),
    ] {
    for j, word in [0x44504631U, address, n, k, 8U] {
      for byte in 0..<4 {
        assert_eq(
          next[pc * 64 + 44 + j * 4 + byte],
          (word >> (byte * 8)).to_byte(),
        )
      }
    }
  }
  assert_eq(hinted.with_descriptor_prefetch().chunk(0), hinted.chunk(0))
  try @device.PreparedProgram::concatenate([hinted]) catch {
    InvalidProgram => ()
    _ => fail("wrong hinted concatenation error")
  } noraise {
    _ => fail("hinted program rechunked")
  }
  let boundary = @device.PreparedProgram::new(Array::make(2048, a)).with_descriptor_prefetch()
  assert_eq(boundary.chunk_count(), 2)
  assert_eq(boundary.descriptor_prefetch_count(), 2046)
  for i in 44..<64 {
    assert_eq(boundary.chunk(0).unwrap()[2046 * 64 + i], b'\x00')
    assert_eq(boundary.chunk(1).unwrap()[i], b'\x00')
  }
}
