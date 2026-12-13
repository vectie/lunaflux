///|
test "SWG1 lowers exactly seven SwiGLU descriptors per layer and preserves all other instructions" {
  let device = @device.parse_contract(contract_text())
  let layout = @layout.prepare(device, metadata(), context=4)
  fn instructions(p : @transfer.DecodeStep) -> Array[Array[UInt32]] {
    let rows = []
    for layer in 0..<p.program_count() {
      let program = p.program(layer).unwrap()
      for c in 0..<program.chunk_count() {
        let bytes = program.chunk(c).unwrap()
        for i in 0..<(bytes.length() / 64) {
          if word(bytes, i * 16) != 0U {
            rows.push(Array::makei(16, j => word(bytes, i * 16 + j)))
          }
        }
      }
    }
    rows
  }
  for position in [0, 3] {
    let old = @transfer.prepare_decode_step(
      device,
      layout,
      position,
      resident=true,
      indirect_bf16=true,
    )
    let new = @transfer.prepare_decode_step(
      device,
      layout,
      position,
      resident=true,
      indirect_bf16=true,
      fused_swiglu=true,
    )
    assert_false(old.uses_fused_swiglu())
    assert_true(new.uses_fused_swiglu())
    let a = instructions(old)
    let b = instructions(new)
    let mut index = 0
    let mut fused = 0
    for row in b {
      if row[0] == 13U && row[10] == 1U {
        let expected = @device.Instruction::fused_swiglu(
          10240, 10240, 13312, 3072,
        ).words()
        assert_eq(row, Array::makei(16, i => expected[i]))
        assert_eq(a[index:index + 7].to_owned().map(r => r[0]), [
          12U, 11U, 2U, 9U, 13U, 3U, 3U,
        ])
        index += 7
        fused += 1
      } else {
        assert_eq(row, a[index])
        index += 1
      }
    }
    assert_eq(fused, 28)
    assert_eq(index, a.length())
    assert_eq(a.length() - b.length(), 168)
  }
}

///|
test "SWG1 rejects partial overlap and scratch overflow but permits exact in-place output" {
  ignore(@device.Instruction::fused_swiglu(0, 0, 64, 64))
  ignore(@device.Instruction::fused_swiglu(64, 0, 64, 64))
  for
    (dst, gate, up, count) in [
      (1, 0, 128, 64),
      (65, 0, 64, 64),
      (0, 32760, 128, 64),
      (0, 128, 32760, 64),
      (0, 128, 256, 0),
    ] {
    try @device.Instruction::fused_swiglu(dst, gate, up, count) catch {
      InvalidRange | InvalidInstruction => ()
      _ => fail("unexpected error")
    } noraise {
      _ => fail("invalid SWG1 accepted")
    }
  }
}
