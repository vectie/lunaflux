///|
/// Bounded rule vocabulary for backend-free numeric admission failures.
#derive(Debug, Eq)
pub(all) enum NumericContractRule {
  Identifier
  ShapeDimension
  ShapeArithmetic
  StorageArithmetic
  UnsupportedValue
  StorageCombination
  ExecutionCombination
  CanonicalBytes
  Digest
}

///|
/// Bounded schema resource whose checked authority was exceeded.
#derive(Debug, Eq)
pub(all) enum NumericSchemaLimit {
  SchemaTensorCount
  SchemaOperationCount
  SchemaRank
  SchemaCanonicalBytes
}

///|
/// Payload-safe failures emitted by the numeric contract package.
#derive(Debug, Eq)
pub(all) suberror NumericContractError {
  InvalidNumericContract(NumericContractRule)
  TensorStorageDigestMismatch
  OperationExecutionDigestMismatch
  NumericSchemaLimitExceeded(NumericSchemaLimit)
}
