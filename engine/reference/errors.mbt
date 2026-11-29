///|
#derive(Debug, Eq)
pub(all) enum ExecutionLimitField {
  Operations
  Tensors
  InputTokens
}

///|
#derive(Debug, Eq)
pub(all) enum ExecutionGraphFailure {
  IdentityMismatch
  OperationLimitExceeded
  TensorLimitExceeded
  InputLimitExceeded
  InputContextExceeded
  InvalidGenerationLength
  MissingActivation
  MissingTensor
  UnsupportedInput
  ShapeMismatch
  FinalOutputMismatch
}

///|
/// Bounded failures from architecture-neutral reference-plan interpretation.
#derive(Debug, Eq)
pub(all) suberror ReferenceExecutionError {
  InvalidLimit(ExecutionLimitField)
  InvalidGraph(ExecutionGraphFailure)
  Kernel(@refkernels.ReferenceKernelError)
  Sampling(@sampling.SamplingError)
}
