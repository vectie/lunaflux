///|
/// Payload-free stages for tensor-parallel group-bootstrap rejection.
#derive(Debug, Eq)
pub(all) enum TensorParallelWorkerBootstrapRule {
  FrameMagic
  FrameVersion
  FrameLength
  FrameChecksum
  FrameReserved
  Digest
  ModelIdentity
  ModelGeneration
  GroupGeneration
  WorldSize
  Rank
  DeviceOrdinal
  Topology
  WorkerContract
  DevicePlan
  ExecutionPlan
  CollectiveContract
  KvContract
  RendezvousId
  DuplicateRank
  IncompleteRankSet
}

///|
/// Bounded startup failures. No model path, device name, request payload, or
/// backend error text crosses this package boundary.
#derive(Debug, Eq)
pub(all) suberror TensorParallelWorkerBootstrapError {
  Rejected(rule~ : TensorParallelWorkerBootstrapRule, rank~ : Int32)
  DestinationTooSmall
  FrameEpochOverflow
  StaleFrame
}

///|
fn rejected(
  rule : TensorParallelWorkerBootstrapRule,
  rank : Int32,
) -> TensorParallelWorkerBootstrapError {
  Rejected(rule~, rank~)
}
