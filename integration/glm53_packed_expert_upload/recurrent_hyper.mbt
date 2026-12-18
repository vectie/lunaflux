///|
/// Full attention sublayer: four residual streams → mHC collapse → weighted
/// input norm → KDA branch → mHC residual publication in one prepared queue.
pub fn GlmRecurrentLayer::with_hyper_connection(
  spec : @glm53_spec.Glm53FlashSpec,
  layer_index~ : Int32,
  maximum_rows~ : Int32,
  maximum_sequences~ : Int32,
  cache_slots~ : Int32,
  maximum_state_bytes~ : Int64,
  evaluation~ : @precision_ir.RecurrentEvaluationLaw = OrderedTokenFloat32,
  matrix_law~ : @precision_ir.DenseDotLaw = ScalarFloat32,
  matrix_staging~ : @matrix.MatrixStaging = Synchronous,
  matrix_tile_rows~ : Int32 = 16,
  matrix_reuse_minimum_inner~ : Int32 = 0,
  retain_first~ : Bool = false,
  hc_reduction~ : @precision_ir.HyperControlReduction = Ordered,
  tensor_publication~ : @precision_ir.ProjectionPublication = ReduceFloat32BeforeRound,
  tensor_group? : (Int32, Int32),
) -> Self raise {
  let branch = GlmRecurrentLayer::new(
    spec,
    layer_index~,
    maximum_rows~,
    maximum_sequences~,
    cache_slots~,
    maximum_state_bytes~,
    evaluation~,
    matrix_law~,
    matrix_staging~,
    matrix_tile_rows~,
    matrix_reuse_minimum_inner~,
    retain_first~,
    tensor_publication~,
    tensor_group?,
  )
  let plan = @precision_ir.HyperConnectionPrecision::new(
    stream_count=spec.hyper_connection_streams(),
    hidden_width=spec.hidden_size(),
    maximum_rows~,
    sinkhorn_iterations=spec.hyper_connection_sinkhorn_iterations(),
    control_epsilon=spec.hyper_connection_epsilon(),
    normalization_epsilon=spec.rms_norm_epsilon(),
    mix_law=RoundedBf16ControlsAndProducts,
    control_square_law=hc_reduction.square_law(),
    control_dot_law=hc_reduction.dot_law(),
  )
  {
    spec,
    layer_index,
    program: branch.program,
    output_pack: branch.output_pack,
    weights: branch.weights,
    hyper: Some(
      @hyper.HyperConnectionFrame::new(
        @hyper_source.hyper_connection_source(
          plan,
          symbol_prefix="glm_hyper_attn_" + layer_index.to_string(),
        ),
      ),
    ),
    ffn: None,
    tensor_group,
    status: Fresh,
  }
}

///|
fn bind_attention_hyper_weights(
  checkpoint : @precision_materialize.PackedCheckpoint,
  spec : @glm53_spec.Glm53FlashSpec,
  layer : Int32,
) -> Array[@precision_materialize.PackedCheckpointWeight] raise {
  let prefix = "model.language_model.layers.\{layer}."
  let streams = spec.hyper_connection_streams()
  let mix = streams * (streams + 2)
  let weights = [
    checkpoint.bind_weight(
      representation=@precision_format.Representation::new(
        format=Bf16,
        rows=mix,
        columns=streams * spec.hidden_size(),
      ),
      payload_name=prefix + "hc_attn_fn",
    ),
  ]
  for (name, width) in [("hc_attn_base", mix), ("hc_attn_scale", 3)] {
    weights.push(
      checkpoint.bind_vector(
        representation=@precision_format.Representation::new(
          format=F32,
          rows=1,
          columns=width,
        ),
        payload_name=prefix + name,
      ),
    )
  }
  weights.push(
    checkpoint.bind_vector(
      representation=@precision_format.Representation::new(
        format=Bf16,
        rows=1,
        columns=spec.hidden_size(),
      ),
      payload_name=prefix + "input_layernorm.weight",
    ),
  )
  weights
}
