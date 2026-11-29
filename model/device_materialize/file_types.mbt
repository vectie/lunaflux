///|
const MAX_TRANSFER_CHUNK_BYTES : Int32 = 16 * 1024 * 1024

///|
/// Startup bounds for streaming one safetensors file into device memory.
///
/// The header has its own independent bound in `safetensors`. Payload I/O and
/// host-to-device copies are split into chunks no larger than
/// `transfer_chunk_bytes`; the loader never owns a complete payload snapshot.
#derive(Debug, Eq)
pub struct DeviceWeightFileLimits {
  priv max_file_bytes : Int64
  priv transfer_chunk_bytes : Int32
  priv safetensors : @safetensors.HeaderLimits
}

///|
pub fn DeviceWeightFileLimits::new(
  max_file_bytes~ : Int64,
  transfer_chunk_bytes~ : Int32,
  safetensors~ : @safetensors.HeaderLimits,
) -> DeviceWeightFileLimits raise DeviceWeightError {
  if max_file_bytes <= 8L {
    raise InvalidFileLimit(FileBytes)
  }
  if transfer_chunk_bytes <= 0 ||
    transfer_chunk_bytes > MAX_TRANSFER_CHUNK_BYTES {
    raise InvalidFileLimit(TransferChunkBytes)
  }
  { max_file_bytes, transfer_chunk_bytes, safetensors, }
}

///|
pub fn DeviceWeightFileLimits::max_file_bytes(
  self : DeviceWeightFileLimits,
) -> Int64 {
  self.max_file_bytes
}

///|
pub fn DeviceWeightFileLimits::transfer_chunk_bytes(
  self : DeviceWeightFileLimits,
) -> Int32 {
  self.transfer_chunk_bytes
}

///|
pub fn DeviceWeightFileLimits::safetensors(
  self : DeviceWeightFileLimits,
) -> @safetensors.HeaderLimits {
  self.safetensors
}

///|
#derive(Eq)
priv struct StreamingTransferRegion {
  reference : @plan.TensorRef
  source_offset_bytes : Int64
  destination_offset_bytes : Int64
  byte_length : Int64
}

///|
priv struct PreparedStreamingLoad[S] {
  source_stamp : S
  payload_offset_bytes : Int64
  layout : DeviceWeightLayout
  regions : ReadOnlyArray[StreamingTransferRegion]
  scratch : FixedArray[Byte]
}

///|
/// Immutable layout from a bounded read-only header inspection.
///
/// The strict relative locator is retained privately so a later load cannot
/// substitute another descendant. Filesystem metadata is not retained as
/// authority: loading reopens beneath a caller-supplied approved root and
/// re-inspects its header before allocating device memory. Payloads are not
/// hashed; the supplied content identity is a label, not a byte attestation.
pub struct DeviceWeightFileInspection {
  priv model : @spec.LlamaModelMetadata
  priv model_plan : @plan.ModelPlan
  priv locator : @approved_fs.ApprovedRelativeLocator
  priv limits : DeviceWeightFileLimits
  priv alignment_bytes : Int64
  priv max_arena_bytes : Int64
  priv payload_offset_bytes : Int64
  priv layout : DeviceWeightLayout
  priv regions : ReadOnlyArray[StreamingTransferRegion]
}

///|
pub fn DeviceWeightFileInspection::content_digest(
  self : DeviceWeightFileInspection,
) -> @spec.ContentDigest {
  self.layout.identity().content()
}

///|
pub fn DeviceWeightFileInspection::layout(
  self : DeviceWeightFileInspection,
) -> DeviceWeightLayout {
  self.layout
}
