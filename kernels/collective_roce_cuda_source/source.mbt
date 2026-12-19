///|
/// Pure MoonBit PTX code generator for the zero-interrupt GPU-doorbell Direct
/// RoCE TP2 FP32 AllReduce kernel. Overlapped L2 weight prefetch on threads
/// `1..threads-1` is emitted directly from `@parallel.PrefetchWindow` plans.
pub fn roce_allreduce_ptx_source(
  symbol~ : String = "lf_roce_allreduce_f32",
  threads~ : Int32 = 512,
  prefetch_windows~ : ArrayView[@parallel.PrefetchWindow] = [],
) -> Bytes {
  let stride_bytes = (threads - 1) * 128
  let has_prefetch = !prefetch_windows.is_empty()
  let prefetch_body = if has_prefetch {
    (
      $|L_PREFETCH:
      $|  setp.eq.u64 %p6, %rd9, 0;
      $|  @%p6 bra L_AFTER_WAIT;
      $|  cvta.to.global.u64 %rd9, %rd9;
      $|  sub.u32 %r12, %r2, 1;
      $|  shl.b32 %r12, %r12, 7;
      $|L_PF_LOOP:
      $|  setp.ge.u32 %p7, %r12, %r11;
      $|  @%p7 bra L_AFTER_WAIT;
      $|  cvt.u64.u32 %rd10, %r12;
      $|  add.u64 %rd11, %rd9, %rd10;
      $|  prefetch.global.L2 [%rd11];
      $|  add.u32 %r12, %r12, \{stride_bytes};
      $|  bra L_PF_LOOP;
    )
  } else {
    (
      $|L_PREFETCH:
      $|  bra L_AFTER_WAIT;
    )
  }
  let ptx =
    $|.version 8.0
    $|.target sm_80
    $|.address_size 64
    $|.visible .entry \{symbol}(
    $|  .param .u64 p0, .param .u64 p1, .param .u64 p2,
    $|  .param .u64 p3, .param .u64 p4, .param .u32 p5,
    $|  .param .u64 p6, .param .u32 p7
    $|) {
    $|  .reg .pred %p<8>;
    $|  .reg .f32 %f<16>;
    $|  .reg .b32 %r<16>;
    $|  .reg .b64 %rd<16>;
    $|  ld.param.u64 %rd0, [p0];
    $|  ld.param.u64 %rd1, [p1];
    $|  ld.param.u64 %rd2, [p2];
    $|  ld.param.u64 %rd3, [p3];
    $|  ld.param.u64 %rd4, [p4];
    $|  ld.param.u32 %r0, [p5];
    $|  ld.param.u64 %rd9, [p6];
    $|  ld.param.u32 %r11, [p7];
    $|  cvta.to.global.u64 %rd0, %rd0;
    $|  cvta.to.global.u64 %rd1, %rd1;
    $|  cvta.to.global.u64 %rd2, %rd2;
    $|  cvta.to.global.u64 %rd3, %rd3;
    $|  cvta.to.global.u64 %rd4, %rd4;
    $|  shr.u32 %r1, %r0, 2;
    $|  mov.u32 %r2, %tid.x;
    $|  mov.u32 %r3, %r2;
    $|L_COPY4:
    $|  setp.ge.u32 %p0, %r3, %r1;
    $|  @%p0 bra L_COPY1_INIT;
    $|  mul.wide.u32 %rd5, %r3, 16;
    $|  add.u64 %rd6, %rd0, %rd5;
    $|  add.u64 %rd7, %rd2, %rd5;
    $|  ld.global.v4.u32 {%r4,%r5,%r6,%r7}, [%rd6];
    $|  st.global.wt.v4.u32 [%rd7], {%r4,%r5,%r6,%r7};
    $|  add.u32 %r3, %r3, \{threads};
    $|  bra L_COPY4;
    $|L_COPY1_INIT:
    $|  shl.b32 %r3, %r1, 2;
    $|  add.u32 %r3, %r3, %r2;
    $|L_COPY1:
    $|  setp.ge.u32 %p1, %r3, %r0;
    $|  @%p1 bra L_RING;
    $|  mul.wide.u32 %rd5, %r3, 4;
    $|  add.u64 %rd6, %rd0, %rd5;
    $|  add.u64 %rd7, %rd2, %rd5;
    $|  ld.global.f32 %f0, [%rd6];
    $|  st.global.wt.f32 [%rd7], %f0;
    $|  add.u32 %r3, %r3, \{threads};
    $|  bra L_COPY1;
    $|L_RING:
    $|  bar.sync 0;
    $|  setp.ne.u32 %p2, %r2, 0;
    $|  @%p2 bra L_PREFETCH;
    $|  ld.volatile.global.u32 %r8, [%rd4+16];
    $|  add.u32 %r8, %r8, 1;
    $|  st.volatile.global.u32 [%rd4+16], %r8;
    $|  shl.b32 %r9, %r0, 2;
    $|  st.volatile.global.u32 [%rd4+4], %r9;
    $|  membar.sys;
    $|  st.volatile.global.u32 [%rd4], %r8;
    $|L_SPIN:
    $|  ld.volatile.global.u32 %r10, [%rd4+8];
    $|  setp.lt.u32 %p3, %r10, %r8;
    $|  @%p3 bra L_SPIN;
    $|  membar.sys;
    $|  bra L_AFTER_WAIT;
    $|\{prefetch_body}
    $|L_AFTER_WAIT:
    $|  bar.sync 0;
    $|  mov.u32 %r3, %r2;
    $|L_SUM4:
    $|  setp.ge.u32 %p4, %r3, %r1;
    $|  @%p4 bra L_SUM1_INIT;
    $|  mul.wide.u32 %rd5, %r3, 16;
    $|  add.u64 %rd6, %rd2, %rd5;
    $|  add.u64 %rd7, %rd3, %rd5;
    $|  add.u64 %rd8, %rd1, %rd5;
    $|  ld.global.v4.f32 {%f0,%f1,%f2,%f3}, [%rd6];
    $|  ld.global.cg.v4.f32 {%f4,%f5,%f6,%f7}, [%rd7];
    $|  add.rn.f32 %f8, %f0, %f4;
    $|  add.rn.f32 %f9, %f1, %f5;
    $|  add.rn.f32 %f10, %f2, %f6;
    $|  add.rn.f32 %f11, %f3, %f7;
    $|  st.global.v4.f32 [%rd8], {%f8,%f9,%f10,%f11};
    $|  add.u32 %r3, %r3, \{threads};
    $|  bra L_SUM4;
    $|L_SUM1_INIT:
    $|  shl.b32 %r3, %r1, 2;
    $|  add.u32 %r3, %r3, %r2;
    $|L_SUM1:
    $|  setp.ge.u32 %p5, %r3, %r0;
    $|  @%p5 bra L_DONE;
    $|  mul.wide.u32 %rd5, %r3, 4;
    $|  add.u64 %rd6, %rd2, %rd5;
    $|  add.u64 %rd7, %rd3, %rd5;
    $|  add.u64 %rd8, %rd1, %rd5;
    $|  ld.global.f32 %f0, [%rd6];
    $|  ld.global.cg.f32 %f4, [%rd7];
    $|  add.rn.f32 %f8, %f0, %f4;
    $|  st.global.f32 [%rd8], %f8;
    $|  add.u32 %r3, %r3, \{threads};
    $|  bra L_SUM1;
    $|L_DONE:
    $|  ret;
    $|}
    $|
  @utf8.encode(ptx)
}
