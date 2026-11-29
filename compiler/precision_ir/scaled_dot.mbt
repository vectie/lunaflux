///|
/// Keep scale application outside raw block accumulation when required by the
/// numeric contract. Matrix accumulation is an arithmetic choice, not a
/// promise of a particular device instruction or execution geometry.
#derive(Debug, Eq)
pub(all) enum ScaledDotReductionLaw {
  DecodeOperandsFloat32
  /// Consume packed operands with block scales in the matrix accumulation;
  /// apply the two tensor-wide scales to the accumulated result afterwards.
  BlockScaledMatrixFloat32(block_columns~ : Int32)
  UnscaledBlockMatrixFloat32(
    block_columns~ : Int32,
    publication~ : Float32AffineLaw,
  )
}

///|
pub extend ScaledDotReductionLaw with Eq::{equal, not_equal}

///|
pub extend ScaledDotReductionLaw with @debug.Debug::{to_repr}
