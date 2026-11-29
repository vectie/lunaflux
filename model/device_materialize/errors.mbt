///|
/// Stable reasons authenticated weights cannot be placed in one device arena.
///
/// Errors retain no model payload, tensor name, path, device pointer, CUDA
/// result number, or vendor diagnostic. Nested file-schema and device errors
/// are themselves bounded public vocabularies.
#derive(Debug, Eq)
pub(all) suberror DeviceWeightError {
  InvalidAlignment
  InvalidArenaLimit
  EmptyBindings
  MissingBinding(reference~ : Int32)
  BindingOrderMismatch(reference~ : Int32)
  LayoutSizeOverflow(reference~ : Int32)
  ArenaTooLarge
  TensorLengthMismatch(reference~ : Int32)
  InvalidFileLimit(DeviceWeightFileLimit)
  FileUnavailable
  FileCloseFailed
  UnsupportedFileType
  FileTooLarge
  FileTruncated
  FileChangedDuringLoad
  ContentDigestMismatch
  InvalidSafetensors(@safetensors_reader.SafetensorsReaderError)
  InvalidLlamaWeights(@llama_weights.LlamaWeightsError)
  InvalidTensorParallelPlan(@llama_tensor_parallel.LlamaTensorParallelError)
  TensorParallelPlanMismatch
  InvalidShardedTransfer(reference~ : Int32, segment~ : Int32)
  DeviceFailed(@device.DeviceError)
  CleanupFailed(stage~ : DeviceWeightFailureStage, @device.DeviceError)
}

///|
/// Bounded stage retained when cleanup failure supersedes the primary error.
/// The native allocation finalizer remains a defensive retry path, but callers
/// must treat this result as a failed load and an unhealthy resource boundary.
#derive(Debug, Eq)
pub(all) enum DeviceWeightFailureStage {
  Transfer
  SourceRevalidation
  SourceClose
}

///|
/// Bounded configuration fields owned by the streaming file loader.
#derive(Debug, Eq)
pub(all) enum DeviceWeightFileLimit {
  FileBytes
  TransferChunkBytes
}
