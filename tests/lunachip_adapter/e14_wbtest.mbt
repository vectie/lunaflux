///|
test "E141 changes only matrix encoding flags in a complete Qwen decode program" {
  let device = @device.parse_contract(contract_text())
  let layout = @layout.prepare(
    device,
    metadata(),
    context=4,
    align_matrices_1k=true,
  )
  for position in [0, 3] {
    let raw = @transfer.prepare_decode_step(
      device,
      layout,
      position,
      resident=true,
      fused_swiglu=true,
    )
    let encoded = @transfer.prepare_decode_step(
      device,
      layout,
      position,
      resident=true,
      fused_swiglu=true,
      lossless_e14=true,
    )
    assert_false(raw.uses_lossless_e14())
    assert_true(encoded.uses_lossless_e14())
    assert_false(encoded.uses_indirect_bf16())
    let a = raw.program(0).unwrap()
    let b = encoded.program(0).unwrap()
    assert_eq(a.chunk_count(), b.chunk_count())
    let mut matrices = 0
    for c in 0..<a.chunk_count() {
      let x = a.chunk(c).unwrap()
      let y = b.chunk(c).unwrap()
      assert_eq(x.length(), y.length())
      for i in 0..<(x.length() / 64) {
        let matrix = word(x, i * 16) == 4U
        if matrix {
          matrices += 1
        }
        for field in 0..<16 {
          assert_eq(
            word(y, i * 16 + field),
            if matrix && field == 10 {
              2U
            } else {
              word(x, i * 16 + field)
            },
          )
        }
      }
    }
    assert_true(matrices >= 28 * 5 + 38)
  }
  try
    @transfer.prepare_decode_step(
      device,
      layout,
      0,
      indirect_bf16=true,
      lossless_e14=true,
    )
  catch {
    InvalidLayout => ()
    _ => fail("unexpected E141 embedding error")
  } noraise {
    _ => fail("raw indirect embedding must reject encoded tied weights")
  }
  for
    (address, rows, columns) in [
      (512UL, 64, 1024),
      (0UL, 32, 1024),
      (0UL, 64, 512),
    ] {
    try
      @device.Instruction::bf16_gemv(
        device,
        4096,
        0,
        address,
        rows,
        columns,
        lossless_e14=true,
      )
    catch {
      InvalidInstruction | InvalidRange => ()
      _ => fail("unexpected E141 shape error")
    } noraise {
      _ => fail("unsupported E141 shape")
    }
  }
}
