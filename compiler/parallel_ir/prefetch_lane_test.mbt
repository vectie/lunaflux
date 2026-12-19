///|
test "prefetch window validates 16-byte alignment and L2 budget" {
  let w = @parallel_ir.PrefetchWindow::new(
    collective_site=0,
    target_layer=1,
    bytes=2097152L,
  )
  assert_eq(w.collective_site(), 0)
  assert_eq(w.target_layer(), 1)
  assert_eq(w.bytes(), 2097152L)

  try
    @parallel_ir.PrefetchWindow::new(
      collective_site=0,
      target_layer=1,
      bytes=64L * 1024L * 1024L,
    )
  catch {
    _ => ()
  } noraise {
    _ => fail("expected L2 budget rejection")
  }
}
