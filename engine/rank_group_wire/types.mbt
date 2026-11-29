///|
const RANK_GROUP_WIRE_MAX_WORLD_SIZE : Int32 = 16

///|
const RANK_GROUP_WIRE_MAX_PAYLOAD_BYTES : Int32 = 67108220

///|
const RANK_GROUP_WIRE_HEADER_BYTES : Int32 = 644

///|
#derive(Debug, Eq)
pub(all) enum RankGroupWireDirection {
  ParentToChild
  ChildToParent
}

///|
#derive(Debug, Eq)
pub(all) enum RankGroupWireSlot {
  A
  B
}

///|
#derive(Debug, Eq)
pub(all) enum RankGroupWirePlanFailure {
  CollectiveFailure
  RankExecutionFailure
}

///|
#derive(Debug, Eq)
pub(all) enum RankGroupWireKind {
  StreamingRequest
  StreamingReply
  Configure
  Ready
  Submit
  PollComplete
  Pending
  Complete
  PlanFailed(RankGroupWirePlanFailure)
  Abort
  Aborted
  Drain
  Drained
  Close
  Closed
}

///|
#derive(Debug, Eq)
pub(all) enum RankGroupWireLifecycle {
  NewGroup
  Configuring
  ReadyGroup
  Executing
  Polling
  Aborting
  AbortedPlan
  Draining
  DrainedGroup
  Closing
  ClosedGroup
  Faulted
}

///|
#derive(Debug, Eq)
pub(all) enum RankGroupWireRule {
  Limit
  Magic
  Version
  Length
  Checksum
  Reserved
  Kind
  Direction
  Slot
  Payload
  Digest
  ModelIdentity
  ModelGeneration
  GroupGeneration
  Rank
  WorldSize
  Sequence
  Binding
  Lifecycle
  TransportLost
  FrameEpoch
  Destination
}

///|
#derive(Debug, Eq)
pub(all) suberror RankGroupWireError {
  Invalid(RankGroupWireRule)
  ProtocolFault(RankGroupWireRule)
  TranscriptFaulted(RankGroupWireRule)
}

///|
pub struct RankGroupWireLimits {
  priv max_payload_bytes : Int32
}

///|
pub struct RankGroupWireBinding {
  priv identity : @spec.ModelIdentity
  priv model_generation_value : UInt64
  priv group_generation_value : UInt64
  priv rank : Int32
  priv world_size : Int32
  priv group_digest : String
  priv topology_digest : String
  priv worker_digest : String
  priv device_plan_digest : String
  priv execution_plan_digest : String
  priv collective_digest : String
  priv kv_digest : String
  priv canonical_digests : FixedArray[Byte]
}

///|
pub struct RankGroupWireFrameBuffer {
  priv limits : RankGroupWireLimits
  priv storage : FixedArray[Byte]
  priv mut epoch : UInt64
  priv mut length : Int32
}

///|
#valtype
pub struct ValidatedRankGroupWireFrame(RankGroupWireFrameBuffer, UInt64)

///|
pub struct RankGroupWireTranscript {
  priv mut streaming_rank : Int32
  priv mut streaming_sequence : UInt64
  priv bindings : FixedArray[RankGroupWireBinding]
  priv rank_states : FixedArray[Int32]
  priv configured_ranks : FixedArray[Bool]
  priv world_size : Int32
  priv mut lifecycle : RankGroupWireLifecycle
  priv mut previous_sequence_value : UInt64
  priv mut active_sequence_value : UInt64
  priv mut active_slot_code : Int32
  priv mut phase_count : Int32
  priv mut phase_target_count : Int32
  priv mut fault_rule : RankGroupWireRule
  priv mut plan_failure_value : RankGroupWirePlanFailure?
  priv mut plan_failure_rank_value : Int32
}

///|
pub extend RankGroupWireDirection with @debug.Debug::{to_repr}

///|
pub extend RankGroupWireDirection with Eq::{not_equal, equal}

///|
pub extend RankGroupWireSlot with @debug.Debug::{to_repr}

///|
pub extend RankGroupWireSlot with Eq::{not_equal, equal}

///|
pub extend RankGroupWirePlanFailure with @debug.Debug::{to_repr}

///|
pub extend RankGroupWirePlanFailure with Eq::{not_equal, equal}

///|
pub extend RankGroupWireKind with @debug.Debug::{to_repr}

///|
pub extend RankGroupWireKind with Eq::{not_equal, equal}

///|
pub extend RankGroupWireLifecycle with @debug.Debug::{to_repr}

///|
pub extend RankGroupWireLifecycle with Eq::{not_equal, equal}

///|
pub extend RankGroupWireRule with @debug.Debug::{to_repr}

///|
pub extend RankGroupWireRule with Eq::{not_equal, equal}

///|
pub extend RankGroupWireError with @debug.Debug::{to_repr}

///|
pub extend RankGroupWireError with Eq::{not_equal, equal}
