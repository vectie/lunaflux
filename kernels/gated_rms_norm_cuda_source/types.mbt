///|
#derive(Debug, Eq)
pub(all) enum GatedRmsNormCudaOperation {
  PerVectorSigmoidGatedRmsNormBf16
}

///|
#derive(Debug, Eq)
pub(all) enum GatedRmsNormNumericalContract {
  OrderedFloat32RmsNormThenSigmoidGateBf16RoundV1
}

///|
#derive(Debug, Eq)
pub(all) suberror GatedRmsNormCudaSourceError {
  InvalidHeadCount
  InvalidHeadDimension
  InvalidMaximumRows
  InvalidEpsilon
  InvalidFunctionSymbol
  OutputSizeOverflow
}

///|
/// Family-neutral serial correctness source for per-vector RMSNorm followed by
/// a pointwise sigmoid gate. It grants no compilation or execution authority.
pub struct GatedRmsNormCudaSource {
  priv operation : GatedRmsNormCudaOperation
  priv numerical_contract : GatedRmsNormNumericalContract
  priv head_count : Int32
  priv head_dimension : Int32
  priv maximum_rows : Int32
  priv epsilon : Double
  priv function_symbol : String
  priv source : Bytes
}
