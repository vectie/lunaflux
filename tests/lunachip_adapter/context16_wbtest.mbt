///|
test "E142 complete Qwen plan changes only matrix layout flags" {
  let device = @device.parse_contract(contract_text())
  let layout = @layout.prepare(
    device,
    metadata(),
    context=4,
    align_matrices_1k=true,
  )
  let old = @transfer.prepare_decode_step(
    device,
    layout,
    3,
    resident=true,
    fused_swiglu=true,
    lossless_e14=true,
  )
  let new = @transfer.prepare_decode_step(
    device,
    layout,
    3,
    resident=true,
    fused_swiglu=true,
    lossless_e14=true,
    context16=true,
  )
  assert_true(new.uses_context16())
  assert_false(old.uses_context16())
  assert_eq(new.program_count(), old.program_count())
  let mut matrices = 0
  for p in 0..<old.program_count() {
    let a = old.program(p).unwrap()
    let b = new.program(p).unwrap()
    assert_eq(a.chunk_count(), b.chunk_count())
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
              4U
            } else {
              word(x, i * 16 + field)
            },
          )
        }
      }
    }
  }
  assert_true(matrices >= 28 * 5 + 38)
  try @transfer.prepare_decode_step(device, layout, 0, context16=true) catch {
    InvalidLayout => ()
    _ => fail("unexpected layout error")
  } noraise {
    _ => fail("E142 without lossless storage admitted")
  }
}
