///|
test "batched GLM stage propagates shared history pages through sparse and recurrent layers" {
  let domain = @history_domain.PagedHistoryDomain::new(
    rows_per_page=16,
    physical_pages=8,
    maximum_context=64,
    maximum_sequences=4,
  ).unwrap()
  let stage = @glm53_packed_expert_upload.GlmDecoderStage::new(
    @glm53_spec.Glm53FlashSpec::official(),
    @pipeline.DecoderStageRange::new(layer_count=45, first_layer=3, end_layer=5),
    maximum_rows=64,
    maximum_history=64,
    maximum_sequences=4,
    cache_slots=8,
    maximum_output_rows=4,
    paged_history=domain,
    index_layer_norm_epsilon=1.0e-5,
    maximum_layer_state_bytes=100000000L,
    maximum_layer_workspace_bytes=100000000L,
    maximum_layer_expert_bytes=5000000000L,
    maximum_text_workspace_bytes=10000000L,
    accuracy=@precision_ir.Accuracy::new(absolute=0.125, relative=0.125),
    matrix_law=ShapeAwareFloat32,
    expert_scaled_dot_law=BlockScaledMatrixFloat32(block_columns=16),
    tensor_group=(0, 2),
  )
  defer stage.close()
  let source = @utf8.decode(stage.source_bytes())
  assert_true(source.contains("page_generations"))
  assert_true(source.contains("row_sequences"))
  assert_true(source.contains("glm_recurrent_4_inputs"))
  assert_false(source.contains("counts[2] != 1"))
  assert_false(source.contains("counts[2]!=1"))
}

///|
test "two-row checkpoints use a distinct serial ABI and reserve the second slot" {
  let domain = @history_domain.PagedHistoryDomain::new(
    rows_per_page=16,
    physical_pages=8,
    maximum_context=64,
    maximum_sequences=4,
  ).unwrap()
  for serial in [false, true] {
    try
      @glm53_packed_expert_upload.GlmDecoderStage::new(
        @glm53_spec.Glm53FlashSpec::official(),
        @pipeline.DecoderStageRange::new(
          layer_count=45,
          first_layer=3,
          end_layer=5,
        ),
        maximum_rows=32,
        maximum_history=64,
        maximum_sequences=4,
        cache_slots=4,
        maximum_output_rows=4,
        retain_first=true,
        paged_history=if serial {
          domain.with_serial_pool_tail()
        } else {
          domain
        },
        index_layer_norm_epsilon=1.0e-5,
        maximum_layer_state_bytes=100000000L,
        maximum_layer_workspace_bytes=100000000L,
        maximum_layer_expert_bytes=5000000000L,
        maximum_text_workspace_bytes=10000000L,
        accuracy=@precision_ir.Accuracy::new(absolute=0.125, relative=0.125),
        matrix_law=ShapeAwareFloat32,
        expert_scaled_dot_law=BlockScaledMatrixFloat32(block_columns=16),
        tensor_group=(0, 2),
      )
    catch {
      @precision_ir.PrecisionPlanError::IllegalPlacement if !serial => ()
      e => raise e
    } noraise {
      stage => {
        defer stage.close()
        assert_true(serial)
        let source = @utf8.decode(stage.source_bytes())
        assert_true(source.contains("#define LF_PAIR_DECODE 1"))
        assert_true(source.contains("glm_pair_recurrent_4_delta"))
        assert_true(source.contains("glm_pair_recurrent_4_conv"))
        assert_true(source.contains("rows==2 && row==0"))
        assert_true(source.contains("selected_indices[0]==selected_indices[1]"))
        assert_eq(stage.verification_bytes(), 0L)
      }
    }
  }
}
