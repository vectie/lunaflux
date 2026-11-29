///|
#derive(Debug, Eq)
pub(all) enum PrefixRmsNormCudaOperation {
  PrefixRmsNormBf16WithOptionalSuffixCopy
}

///|
#derive(Debug, Eq)
pub(all) enum PrefixRmsNormNumericalContract {
  OrderedFloat32PrefixReductionBf16RoundAndBitExactSuffixCopyV1
  VectorizedTreeFloat32PrefixReductionBf16RoundAndBitExactSuffixCopyV1(
    @precision.SquareReductionLaw,
  )
}

///|
#derive(Debug, Eq)
pub(all) suberror PrefixRmsNormCudaSourceError {
  InvalidPrefixWidth
  InvalidSuffixWidth
  InvalidMaximumRows
  InvalidEpsilon
  InvalidFunctionSymbol
  UnsupportedSquareReductionLaw
}

///|
/// Family-neutral source for RMS-normalizing a row prefix while copying an
/// optional suffix to a distinct output. It grants no compilation authority.
pub struct PrefixRmsNormCudaSource {
  priv operation : PrefixRmsNormCudaOperation
  priv numerical_contract : PrefixRmsNormNumericalContract
  priv prefix_width : Int32
  priv suffix_width : Int32
  priv maximum_rows : Int32
  priv epsilon : Double
  priv function_symbol : String
  priv source : Bytes
  priv threads : Int32
}
