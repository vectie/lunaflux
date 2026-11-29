///|
/// Bounded dynamic NCCL loader state. Vendor result codes, library paths, and
/// vendor strings never enter this representation.
#derive(Debug, Eq)
pub(all) enum NcclAvailability {
  Available
  UnsupportedPlatform
  LibraryMissing
  AbiIncomplete
  VersionUnavailable
}

///|
#derive(Debug, Eq)
pub struct NcclRuntimeInventory {
  priv availability : NcclAvailability
  priv version_code : Int32
}

///|
pub fn NcclRuntimeInventory::availability(
  self : NcclRuntimeInventory,
) -> NcclAvailability {
  self.availability
}

///|
pub fn NcclRuntimeInventory::version_code(self : NcclRuntimeInventory) -> Int32 {
  self.version_code
}

///|
/// Root-free proof that one already-loaded runtime met caller-owned bounds.
pub struct NcclRuntimeAdmission {
  priv version_code : Int32
}

///|
pub fn NcclRuntimeAdmission::version_code(self : NcclRuntimeAdmission) -> Int32 {
  self.version_code
}

///|
/// Opaque fixed-size rendezvous identity. It carries no rank or root authority.
pub struct NcclCommunicatorId {
  priv bytes : FixedArray[Byte]
}

///|
#derive(Debug, Eq)
pub(all) enum NcclCollectiveOperation {
  AllReduce
  AllGather
  ReduceScatter
}

///|
#derive(Debug, Eq)
pub(all) enum NcclOperation {
  RuntimeAdmission
  CommunicatorIdCreate
  CommunicatorCreate
  CollectiveAdmission
  CollectiveExecution
  CommunicatorInvalidate
  CommunicatorClose
  CommunicatorAbort
}

///|
/// Payload-safe private-native failure. No vendor code, text, path, or handle
/// can cross this boundary.
#derive(Debug, Eq)
pub(all) suberror NcclError {
  Unavailable(NcclOperation)
  VersionMismatch(NcclOperation)
  InvalidArgument(NcclOperation)
  Closed(NcclOperation)
  Busy(NcclOperation)
  RuntimeFailure(NcclOperation)
  GenerationMismatch(NcclOperation)
  SequenceMismatch(NcclOperation)
  Failed(NcclOperation)
}

///|
/// One explicitly owned native communicator for one admitted rank.
type NcclCommunicator
