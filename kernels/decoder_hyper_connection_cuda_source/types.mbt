///|
#derive(Debug, Eq)
pub(all) enum DecoderHyperConnectionCudaOperation {
  BlockControlV1
  StagedFunctionAndCollapseV1
  StagedSinkhornV1
  PreReduceV1
  PostCombineV1
  HeadReduceV1
}

///|
#derive(Debug, Eq)
pub(all) enum DecoderHyperConnectionNumericalContract {
  OrderedF32BlockControlV1
  OrderedF32FunctionBf16CollapseV1
  OrderedF32ProjectionThenNormalizeBf16CollapseV1
  RefinedControlFunctionBf16CollapseV1(
    control~ : @precision.HyperConnectionControlLaw,
    square~ : @precision.SquareReductionLaw,
    dot~ : @precision.DotReductionLaw,
    vector_affine~ : @precision.Float32AffineLaw,
    sigmoid~ : @precision.SigmoidEvaluationLaw,
    root~ : @precision.ReciprocalRootLaw,
  )
  RefinedControlFunctionBf16CollapseV2(
    control~ : @precision.HyperConnectionControlLaw,
    square~ : @precision.SquareReductionLaw,
    dot~ : @precision.DotReductionLaw,
    vector_affine~ : @precision.Float32AffineLaw,
    sigmoid~ : @precision.SigmoidEvaluationLaw,
    root~ : @precision.ReciprocalRootLaw,
    matrix_affine~ : @precision.Float32AffineLaw,
    matrix_sum~ : @precision.SumReductionLaw,
  )
  OrderedF32PositiveSinkhornV1
  ExplicitF32PositiveSinkhornV1(sum~ : @precision.SumReductionLaw)
  OrderedF32PreReduceBf16RoundV1
  OrderedF32PostCombineBf16RoundV1
  OrderedF32TransposedPostCombineBf16RoundV1
  OrderedF32HeadControlReductionBf16RoundV1
}

///|
#derive(Debug, Eq)
pub(all) suberror DecoderHyperConnectionCudaSourceError {
  InvalidStreamWidth
  InvalidHiddenWidth
  InvalidMaximumRows
  InvalidIterationCount
  InvalidEpsilon
  InvalidFunctionSymbol
  InvalidNumericalContract
}

///|
/// Family-neutral deterministic mHC block-control CUDA source. This is source
/// evidence only and grants no compiler, artifact, loader, or launch authority.
pub struct DecoderHyperConnectionCudaSource {
  priv operation : DecoderHyperConnectionCudaOperation
  priv numerical_contract : DecoderHyperConnectionNumericalContract
  priv stream_width : Int32
  priv hidden_width : Int32
  priv maximum_rows : Int32
  priv sinkhorn_iterations : Int32
  priv control_epsilon : Double
  priv normalization_epsilon : Double
  priv function_symbol : String
  priv source : Bytes
}

///|
/// Family-neutral staged mHC function source. It produces post controls, the
/// positive row-softmax matrix that precedes Sinkhorn, and one BF16 collapsed
/// branch input. It grants no execution or artifact authority.
pub struct DecoderHyperConnectionFunctionCudaSource {
  priv operation : DecoderHyperConnectionCudaOperation
  priv numerical_contract : DecoderHyperConnectionNumericalContract
  priv stream_width : Int32
  priv hidden_width : Int32
  priv maximum_rows : Int32
  priv control_epsilon : Double
  priv normalization_epsilon : Double
  priv function_symbol : String
  priv source : Bytes
}

///|
/// Family-neutral staged positive-matrix Sinkhorn source. Its input is already
/// row-softmaxed and epsilon-shifted by the function stage.
pub struct DecoderHyperConnectionSinkhornCudaSource {
  priv operation : DecoderHyperConnectionCudaOperation
  priv numerical_contract : DecoderHyperConnectionNumericalContract
  priv stream_width : Int32
  priv maximum_rows : Int32
  priv sinkhorn_iterations : Int32
  priv control_epsilon : Double
  priv function_symbol : String
  priv source : Bytes
}

///|
/// Family-neutral deterministic mHC pre-reduction CUDA source. It grants no
/// compiler, artifact, loader, or launch authority.
pub struct DecoderHyperConnectionPreReduceCudaSource {
  priv operation : DecoderHyperConnectionCudaOperation
  priv numerical_contract : DecoderHyperConnectionNumericalContract
  priv stream_width : Int32
  priv hidden_width : Int32
  priv maximum_rows : Int32
  priv function_symbol : String
  priv source : Bytes
}

///|
/// Family-neutral deterministic mHC post-combination CUDA source. It grants
/// no compiler, artifact, loader, or launch authority.
pub struct DecoderHyperConnectionPostCombineCudaSource {
  priv operation : DecoderHyperConnectionCudaOperation
  priv numerical_contract : DecoderHyperConnectionNumericalContract
  priv stream_width : Int32
  priv hidden_width : Int32
  priv maximum_rows : Int32
  priv function_symbol : String
  priv source : Bytes
}

///|
/// Family-neutral deterministic mHC head-reduction CUDA source. It grants no
/// compiler, artifact, loader, or launch authority.
pub struct DecoderHyperConnectionHeadReduceCudaSource {
  priv operation : DecoderHyperConnectionCudaOperation
  priv numerical_contract : DecoderHyperConnectionNumericalContract
  priv stream_width : Int32
  priv hidden_width : Int32
  priv maximum_rows : Int32
  priv control_epsilon : Double
  priv normalization_epsilon : Double
  priv function_symbol : String
  priv source : Bytes
}
