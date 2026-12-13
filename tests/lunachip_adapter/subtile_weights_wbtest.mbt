///|
test "E144 preserves every complete-model operation except its explicit weight layout flag" {
  let device = @device.parse_contract(contract_text())
  let layout = @layout.prepare(
    device,
    metadata(),
    context=4,
    align_matrices_1k=true,
  )
  for position in [0, 3] {
    let old = @transfer.prepare_decode_step(
      device,
      layout,
      position,
      resident=true,
      fused_swiglu=true,
      lossless_e14=true,
      context16=true,
      contiguous_weights=true,
    )
    let new = @transfer.prepare_decode_step(
      device,
      layout,
      position,
      resident=true,
      fused_swiglu=true,
      lossless_e14=true,
      context16=true,
      contiguous_weights=true,
      subtile_weights=true,
    )
    assert_false(old.uses_subtile_weights())
    assert_true(new.uses_subtile_weights())
    assert_eq(old.constants(), new.constants())
    assert_eq(old.program_count(), new.program_count())
    let mut matrices = 0
    for p in 0..<old.program_count() {
      let a = old.program(p).unwrap()
      let b = new.program(p).unwrap()
      assert_true(a.store_pass_plan() == b.store_pass_plan())
      assert_true(a.matrix_row_write_plan() == b.matrix_row_write_plan())
      assert_eq(a.chunk_count(), b.chunk_count())
      for c in 0..<a.chunk_count() {
        let x = a.chunk(c).unwrap()
        let y = b.chunk(c).unwrap()
        assert_eq(x.length(), y.length())
        for i in 0..<(x.length() / 64) {
          let matrix = word(x, i * 16) == 4U
          if matrix {
            matrices += 1
            assert_eq(word(x, i * 16 + 10), 5U)
          }
          for field in 0..<16 {
            assert_eq(
              word(y, i * 16 + field),
              if matrix && field == 10 {
                6U
              } else {
                word(x, i * 16 + field)
              },
            )
          }
        }
      }
    }
    assert_eq(matrices, 178)
  }
  try
    @transfer.prepare_decode_step(
      device,
      layout,
      0,
      lossless_e14=true,
      context16=true,
      subtile_weights=true,
    )
  catch {
    InvalidLayout => ()
    _ => fail("unexpected layout rejection")
  } noraise {
    _ => fail("missing E144 parent layout admitted")
  }
}
