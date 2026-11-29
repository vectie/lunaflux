///|
/// Stable startup area for local tensor-parallel admission failures.
#derive(Debug, Eq)
pub(all) enum TensorParallelAdmissionArea {
  Declaration
  Support
  Topology
  RankBinding
  RankMemory
  Aggregate
}

///|
/// Payload-safe rejection reason. No device name, vendor diagnostic, path, or
/// model data enters this vocabulary.
#derive(Debug, Eq)
pub(all) enum TensorParallelAdmissionReason {
  InvalidCount
  InvalidRank
  InvalidWorld
  InvalidOrdinal
  InvalidDeviceIdentity
  InvalidPeerCount
  InvalidMemory
  CrossNodeUnsupported
  PipelineUnsupported
  CountMismatch
  RankMismatch
  WorldMismatch
  OrdinalMismatch
  DeviceIdentityMismatch
  TargetMismatch
  IncompletePeerLinks
  CeilingExceedsPhysical
  ReservationExceedsCeiling
  Overflow
}

///|
/// Bounded startup rejection. `rank` is an array position or `-1` when the
/// rejection applies to the complete topology.
#derive(Debug, Eq)
pub(all) suberror TensorParallelAdmissionError {
  Rejected(
    area~ : TensorParallelAdmissionArea,
    reason~ : TensorParallelAdmissionReason,
    rank~ : Int32,
  )
}

///|
fn reject(
  area : TensorParallelAdmissionArea,
  reason : TensorParallelAdmissionReason,
  rank : Int32,
) -> TensorParallelAdmissionError {
  let bounded_rank = if rank >= 0 && rank < MAX_TENSOR_PARALLEL_RANKS {
    rank
  } else {
    -1
  }
  Rejected(area~, reason~, rank=bounded_rank)
}
