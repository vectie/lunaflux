///|
test "roce doorbell PTX lowers directly from PrefetchWindow plans with zero macros" {
  let w = @parallel.PrefetchWindow::new(
    collective_site=0,
    target_layer=1,
    bytes=262144L,
  )
  let ptx = @utf8.decode(
    @collective_roce_cuda_source.roce_allreduce_ptx_source(
      threads=512,
      prefetch_windows=[w],
    ),
  )
  assert_true(ptx.contains(".visible .entry lf_roce_allreduce_f32("))
  assert_true(ptx.contains("prefetch.global.L2 [%rd11];"))
  assert_true(ptx.contains("add.u32 %r12, %r12, 65408;"))
  assert_false(ptx.contains("#ifdef"))

  let ptx_no_pf = @utf8.decode(
    @collective_roce_cuda_source.roce_allreduce_ptx_source(
      threads=512,
      prefetch_windows=[],
    ),
  )
  assert_false(ptx_no_pf.contains("prefetch.global.L2"))
}
