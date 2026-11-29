///|
#derive(Debug, Eq)
pub(all) enum RouterProjectionCudaOperation {
  Float32InputBf16WeightFloat32OutputProjection
}

///|
#derive(Debug, Eq)
pub(all) enum RouterProjectionNumericalContract {
  OrderedFloat32AccumulationNoBiasV1
}

///|
#derive(Debug, Eq)
pub(all) suberror RouterProjectionCudaSourceError {
  InvalidInputWidth
  InvalidOutputWidth
  InvalidMaximumRows
  InvalidFunctionSymbol
  DimensionOverflow
}

///|
/// Family-neutral source for a correctness-grade F32-input, BF16-weight,
/// F32-output projection. It grants no compilation or execution authority.
pub struct RouterProjectionCudaSource {
  priv operation : RouterProjectionCudaOperation
  priv numerical_contract : RouterProjectionNumericalContract
  priv input_width : Int32
  priv output_width : Int32
  priv maximum_rows : Int32
  priv function_symbol : String
  priv source : Bytes
}
