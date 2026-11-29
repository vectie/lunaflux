///|
/// Model-neutral collectives supported by the initial private device owner.
#derive(Debug, Eq)
pub(all) enum TensorCollectiveKind {
  Bf16SumAllReduce
  Bf16AllGather
  F32SumAllReduce
  F32AllGather
}

///|
/// Canonical identity of one immutable rank-local collective contract.
#derive(Debug, Eq)
pub struct TensorCollectiveContractDigest {
  priv hex : String
}

///|
/// One immutable scalar site copied into device-owned startup storage.
#derive(Debug, Eq)
pub struct TensorCollectiveSite {
  priv sequence : Int32
  priv operation_id : Int32
  priv kind : TensorCollectiveKind
  priv full_width : Int32
  priv local_width : Int32
}

///|
/// Model-neutral, immutable per-rank collective contract. Parallel fixed
/// arrays avoid model-family objects and request-path allocation.
pub struct TensorCollectiveContract {
  priv digest : TensorCollectiveContractDigest
  priv rank : Int32
  priv world_size : Int32
  priv max_query_tokens : Int32
  priv sequences : FixedArray[Int32]
  priv operation_ids : FixedArray[Int32]
  priv kinds : FixedArray[Int32]
  priv full_widths : FixedArray[Int32]
  priv local_widths : FixedArray[Int32]
}

///|
/// Bounded process-lifetime collective runtime inventory. This mirrors no
/// backend result code, path, symbol, or handle.
#derive(Debug, Eq)
pub(all) enum TensorCollectiveRuntimeAvailability {
  CollectiveRuntimeAvailable
  CollectiveRuntimeUnsupportedPlatform
  CollectiveRuntimeLibraryMissing
  CollectiveRuntimeAbiIncomplete
  CollectiveRuntimeVersionUnavailable
}

///|
/// Authority-free collective runtime observation for startup diagnostics.
#derive(Debug, Eq)
pub struct TensorCollectiveRuntimeInventory {
  priv availability : TensorCollectiveRuntimeAvailability
  priv version_code : Int32
}

///|
/// Root-free admission of the immutable process-lifetime NCCL dispatch.
pub struct TensorCollectiveRuntime {
  priv raw : @nccl.NcclRuntimeAdmission
}

///|
/// Opaque rendezvous identity. It carries no rank, model, or root authority.
pub struct TensorCollectiveGroupId {
  priv raw : @nccl.NcclCommunicatorId
}

///|
#derive(Debug, Eq)
enum TensorCollectiveOwnerState {
  CollectiveOwnerStarting
  CollectiveOwnerLive
  CollectiveOwnerInFlight
  CollectiveOwnerFailed
  CollectiveOwnerClosed
}

///|
/// Thread-confined owner of one rank communicator and immutable site table.
pub struct TensorCollectiveOwner {
  priv context : Context
  priv contract : TensorCollectiveContract
  priv communicator : @nccl.NcclCommunicator
  priv generation : UInt64
  priv mut state : TensorCollectiveOwnerState
  priv mut plan_sequence : UInt64
  priv mut next_global_sequence : UInt64
  priv mut next_site_index : Int32
  priv mut pending_plan_sequence : UInt64
  priv mut pending_global_sequence : UInt64
  priv mut pending_site_index : Int32
}

///|
pub extend TensorCollectiveKind with @debug.Debug::{to_repr}

///|
pub extend TensorCollectiveKind with Eq::{not_equal, equal}

///|
pub extend TensorCollectiveContractDigest with @debug.Debug::{to_repr}

///|
pub extend TensorCollectiveContractDigest with Eq::{not_equal, equal}

///|
pub extend TensorCollectiveSite with @debug.Debug::{to_repr}

///|
pub extend TensorCollectiveSite with Eq::{not_equal, equal}

///|
pub extend TensorCollectiveRuntimeAvailability with @debug.Debug::{to_repr}

///|
pub extend TensorCollectiveRuntimeAvailability with Eq::{not_equal, equal}

///|
pub extend TensorCollectiveRuntimeInventory with @debug.Debug::{to_repr}

///|
pub extend TensorCollectiveRuntimeInventory with Eq::{not_equal, equal}

///|
pub extend TensorCollectiveOwnerState with @debug.Debug::{to_repr}

///|
pub extend TensorCollectiveOwnerState with Eq::{not_equal, equal}
