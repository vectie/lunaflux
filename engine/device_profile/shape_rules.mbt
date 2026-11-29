///|
fn operation_output_width(
  operation : @device_plan.StaticOperation,
) -> Int64 raise DeviceProfileError {
  let width = match (operation.kind(), operation.shape()) {
    (Embedding, EmbeddingShape(width~, ..)) => width.to_int64()
    (RmsNorm, NormalizationShape(width~, ..)) => width.to_int64()
    (QkvProjection, ProjectionShape(output_width~, ..)) =>
      output_width.to_int64()
    (
      QkRmsNorm,
      QkNormalizationShape(query_heads~, kv_heads~, head_dimension~, ..),
    ) => {
      let operation_id = operation.id()
      let total_heads = checked_add(
        query_heads.to_int64(),
        checked_multiply(kv_heads.to_int64(), 2L, operation_id),
        operation_id,
      )
      checked_multiply(total_heads, head_dimension.to_int64(), operation_id)
    }
    (RotaryEmbedding, RotaryShape(query_heads~, kv_heads~, head_dimension~, ..)) => {
      let operation_id = operation.id()
      let kv_twice = checked_multiply(kv_heads.to_int64(), 2L, operation_id)
      checked_multiply(
        checked_add(query_heads.to_int64(), kv_twice, operation_id),
        head_dimension.to_int64(),
        operation_id,
      )
    }
    (CausalAttention, AttentionShape(query_heads~, head_dimension~, ..)) =>
      checked_multiply(
        query_heads.to_int64(),
        head_dimension.to_int64(),
        operation.id(),
      )
    (OutputProjection | LanguageModelHead, ProjectionShape(output_width~, ..)) =>
      output_width.to_int64()
    (ResidualAdd, ElementwiseShape(width~)) => width.to_int64()
    (GatedMlp, GatedMlpShape(hidden_size~, ..)) => hidden_size.to_int64()
    _ => raise InvalidOperation(operation.id(), Shape)
  }
  if width <= 0L {
    raise InvalidOperation(operation.id(), Shape)
  }
  width
}

///|
fn expected_activation_widths(
  operation : @device_plan.StaticOperation,
) -> ReadOnlyArray[Int64] raise DeviceProfileError {
  let widths : Array[Int64] = match (operation.kind(), operation.shape()) {
    (Embedding, EmbeddingShape(..)) => []
    (RmsNorm, NormalizationShape(width~, ..)) => [width.to_int64()]
    (QkvProjection, ProjectionShape(input_width~, ..)) =>
      [input_width.to_int64()]
    (
      QkRmsNorm,
      QkNormalizationShape(query_heads~, kv_heads~, head_dimension~, ..),
    ) => {
      let operation_id = operation.id()
      let total_heads = checked_add(
        query_heads.to_int64(),
        checked_multiply(kv_heads.to_int64(), 2L, operation_id),
        operation_id,
      )
      [checked_multiply(total_heads, head_dimension.to_int64(), operation_id)]
    }
    (RotaryEmbedding, RotaryShape(query_heads~, kv_heads~, head_dimension~, ..)) => {
      let operation_id = operation.id()
      let total_heads = checked_add(
        query_heads.to_int64(),
        checked_multiply(kv_heads.to_int64(), 2L, operation_id),
        operation_id,
      )
      [checked_multiply(total_heads, head_dimension.to_int64(), operation_id)]
    }
    (CausalAttention, AttentionShape(query_heads~, kv_heads~, head_dimension~)) => {
      let operation_id = operation.id()
      let total_heads = checked_add(
        query_heads.to_int64(),
        checked_multiply(kv_heads.to_int64(), 2L, operation_id),
        operation_id,
      )
      [checked_multiply(total_heads, head_dimension.to_int64(), operation_id)]
    }
    (OutputProjection | LanguageModelHead, ProjectionShape(input_width~, ..)) =>
      [input_width.to_int64()]
    (ResidualAdd, ElementwiseShape(width~)) => {
      let width = width.to_int64()
      [width, width]
    }
    (GatedMlp, GatedMlpShape(hidden_size~, ..)) => [hidden_size.to_int64()]
    _ => raise InvalidOperation(operation.id(), Shape)
  }
  for width in widths {
    if width <= 0L {
      raise InvalidOperation(operation.id(), Shape)
    }
  }
  ReadOnlyArray::from_array(widths)
}

///|
fn valid_input_roles(operation : @device_plan.StaticOperation) -> Bool {
  let inputs = operation.inputs()
  match operation.kind() {
    Embedding =>
      inputs.length() == 2 &&
      inputs[0] is ExternalInput(TokenIds) &&
      inputs[1] is WeightRegion(_)
    RmsNorm | OutputProjection | LanguageModelHead =>
      inputs.length() == 2 &&
      inputs[0] is ActivationValue(_) &&
      inputs[1] is WeightRegion(_)
    QkvProjection | GatedMlp =>
      inputs.length() == 4 &&
      inputs[0] is ActivationValue(_) &&
      inputs[1] is WeightRegion(_) &&
      inputs[2] is WeightRegion(_) &&
      inputs[3] is WeightRegion(_)
    QkRmsNorm =>
      inputs.length() == 3 &&
      inputs[0] is ActivationValue(_) &&
      inputs[1] is WeightRegion(_) &&
      inputs[2] is WeightRegion(_)
    RotaryEmbedding | CausalAttention =>
      inputs.length() == 1 && inputs[0] is ActivationValue(_)
    ResidualAdd =>
      inputs.length() == 2 &&
      inputs[0] is ActivationValue(_) &&
      inputs[1] is ActivationValue(_)
  }
}
