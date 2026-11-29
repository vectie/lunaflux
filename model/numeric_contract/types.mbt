///|
/// SHA-256 identity of one canonical tensor-storage contract.
#derive(Debug, Eq, Hash)
#valtype
pub struct TensorStorageDigest {
  priv value : String
}

///|
/// SHA-256 identity of one canonical operation-execution contract.
#derive(Debug, Eq, Hash)
#valtype
pub struct OperationExecutionDigest {
  priv value : String
}

///|
/// SHA-256 identity of one complete model numeric schema.
#derive(Debug, Eq, Hash)
#valtype
pub struct ModelNumericSchemaDigest {
  priv value : String
}

///|
/// Stable tensor position inside a reference-free numeric schema.
#derive(Debug, Eq, Hash)
#valtype
pub struct NumericTensorOrdinal {
  priv value : Int32
}

///|
/// Stable operation position inside a reference-free numeric schema.
#derive(Debug, Eq, Hash)
#valtype
pub struct NumericOperationOrdinal {
  priv value : Int32
}

///|
/// Typed scale-metadata ordinal in the same numeric schema.
#derive(Debug, Eq, Hash)
#valtype
pub struct ScaleTensorOrdinal {
  priv value : Int32
}

///|
/// Typed zero-point-metadata ordinal in the same numeric schema.
#derive(Debug, Eq, Hash)
#valtype
pub struct ZeroPointTensorOrdinal {
  priv value : Int32
}

///|
/// Typed codebook-metadata ordinal in the same numeric schema.
#derive(Debug, Eq, Hash)
#valtype
pub struct CodebookTensorOrdinal {
  priv value : Int32
}

///|
/// Exact conversion semantics applied before values enter storage or compute.
#derive(Debug, Eq)
pub struct NumericConversion {
  priv rounding : RoundingPolicy
  priv saturation : SaturationPolicy
  priv finite_values : FiniteValuePolicy
}

///|
/// Immutable representation contract for exactly one stored tensor.
///
/// Metadata requirements are reference-free representation semantics. The
/// model plan binds them to exact typed tensor references.
#derive(Debug, Eq)
pub struct TensorStorageContract {
  priv dtype : StorageDType
  priv layout : StorageLayout
  priv encoding : StorageEncoding
  priv scale_granularity : ScaleGranularity
  priv zero_point : ZeroPointMode
  priv codebook_layout : CodebookLayout
  priv conversion : NumericConversion
  priv canonical_length : Int32
  priv digest : TensorStorageDigest
}

///|
/// Immutable compute contract for exactly one semantic operation.
///
/// Activation, stored-tensor, accumulator, and output precision are distinct
/// fields. This value cannot describe a whole model.
#derive(Debug, Eq)
pub struct OperationExecutionContract {
  priv activation_input : ComputeDType
  priv activation_compute : ComputeDType
  priv activation_scale : ActivationScalePolicy
  priv tensor_input : ComputeDType
  priv accumulator : AccumulatorDType
  priv output : ComputeDType
  priv conversion : NumericConversion
  priv order : OperationOrderPolicy
  priv canonical_length : Int32
  priv digest : OperationExecutionDigest
}

///|
/// Generic role of one numeric-schema tensor entry.
#derive(Debug, Eq, Hash)
#valtype
pub struct NumericTensorRole {
  priv value : Int32
}

///|
/// One reference-free tensor schema entry with stable metadata ordinals.
#derive(Debug, Eq)
pub struct NumericTensorSchema {
  priv ordinal : NumericTensorOrdinal
  priv role : NumericTensorRole
  priv shape : NumericShape
  priv storage : TensorStorageContract
  priv scale : ScaleTensorOrdinal?
  priv zero_point : ZeroPointTensorOrdinal?
  priv codebook : CodebookTensorOrdinal?
}

///|
/// One reference-free operation schema entry.
#derive(Debug, Eq)
pub struct NumericOperationSchema {
  priv ordinal : NumericOperationOrdinal
  priv execution : OperationExecutionContract
}

///|
/// Complete canonical numeric identity for one model plan.
#derive(Debug, Eq)
pub struct ModelNumericSchema {
  priv tensors : ReadOnlyArray[NumericTensorSchema]
  priv operations : ReadOnlyArray[NumericOperationSchema]
  priv canonical_length : Int32
  priv digest : ModelNumericSchemaDigest
}
