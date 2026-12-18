///|
test "only complete RMS stripes retain their collapse in the owning lane" {
  for hidden in [320, 4096, 8192] {
    let law = @precision.SquareReductionLaw::VectorizedTreeFloat32(
      partitions=256,
      vector_width=1,
    )
    let plan = @precision.HyperConnectionPrecision::new(
      stream_count=4,
      hidden_width=hidden,
      maximum_rows=64,
      sinkhorn_iterations=20,
      control_epsilon=1.0e-6,
      normalization_epsilon=1.0e-5,
      mix_law=RoundedBf16ControlsAndProducts,
      control_square_law=law,
      control_dot_law=StripedTreeFloat32(partitions=256),
      normalization_square_law=law,
    )
    let text = @utf8.decode(
      @decoder_hyper_connection_cuda_source.fused_control_tail_source(
        plan,
        symbol_prefix="tail",
      ),
    )
    assert_eq(text.contains("kept[16]"), hidden == 4096)
    assert_eq(text.contains("gamma[16]"), hidden == 4096)
    assert_eq(text.contains("stage[column]"), hidden == 320)
    assert_eq(text.contains("kept[slot]"), hidden == 4096)
    assert_eq(text.contains("gamma[slot]"), hidden == 4096)
    assert_true(text.contains("collapsed["))
  }
}
