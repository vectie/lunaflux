///|
const MAX_RANK_GROUP_WORLD_SIZE : Int32 = 16

///|
#derive(Debug, Eq)
pub(all) enum RankGroupLifecycle {
  Ready
  Executing
  Completed
  Faulted
  Closed
}

///|
#derive(Debug, Eq)
pub(all) enum RankGroupRule {
  WorldSize
  Rank
  LeaderRank
  FollowerRank
  GroupGeneration
  GroupEpoch
  ModelPlanGeneration
  PlanSequence
  Submission
  PlanBufferSet
  Completion
  DuplicateFollowerAck
  FollowersPending
  Deadline
  TimeRegression
  FailurePublication
  LostRankDrain
  DuplicateDrainAck
  DrainPending
}

///|
#derive(Debug, Eq)
pub(all) enum RankGroupFailureReason {
  ProtocolViolation(RankGroupRule)
  DeadlineExpired
  RankLost
  CollectiveFailure
  RankExecutionFailure
  HostFailure
}

///|
#derive(Debug, Eq)
pub(all) suberror RankGroupError {
  Invalid(RankGroupRule)
  InvalidLifecycle(expected~ : RankGroupLifecycle, actual~ : RankGroupLifecycle)
  ProtocolFault(RankGroupRule)
  GroupFaulted(RankGroupFailureReason)
  NotReady(RankGroupRule)
}

///|
#derive(Debug, Eq, Hash)
pub struct RankGroupGeneration {
  priv value : UInt64
}

///|
pub struct RankGroupOwner {
  priv identity : @spec.ModelIdentity
  priv model_plan_generation_value : UInt64
  priv generation : RankGroupGeneration
  priv world_size : Int32
  priv plan_buffer_identities : FixedArray[@worker_protocol.PlanBufferIdentity]
  priv mut lifecycle : RankGroupLifecycle
  priv mut epoch : UInt64
  priv mut previous_sequence_value : UInt64
  priv mut active_sequence_value : UInt64
  priv mut active_started_tick : UInt64
  priv mut active_deadline_tick : UInt64
  priv mut active_plan_buffer_index : Int32
  priv follower_acks : FixedArray[Bool]
  priv drained_ranks : FixedArray[Bool]
  priv lost_ranks : FixedArray[Bool]
  priv mut follower_ack_count : Int32
  priv mut failure_reason : RankGroupFailureReason
  priv mut failure_rank : Int32
  priv mut failure_published : Bool
  priv mut drain_count : Int32
}

///|
/// Exact rank-group publication for one authenticated semantic worker plan.
/// Its private constructor prevents a caller from substituting a different
/// plan owner that merely repeats the same scalar sequence.
#valtype
pub struct SubmittedRankGroupPlan(RankGroupOwner, UInt64)

///|
/// Immutable rank-specific view of one exact group-plan epoch.
#valtype
pub struct RankPlanLease(RankGroupOwner, UInt64, Int32)

///|
/// Payload-free follower result suitable for fixed scalar framing.
#valtype
pub struct RankExecutionAck(UInt64, UInt64, UInt64, Int32, Int32)

///|
/// Authenticated successful group result. Only rank zero contributes the
/// canonical completion payload; every follower has already acknowledged.
#valtype
pub struct CompletedRankGroupPlan(RankGroupOwner, UInt64)

///|
/// One-shot payload-safe terminal failure publication.
#valtype
pub struct RankGroupFailureReport(
  UInt64,
  UInt64,
  RankGroupFailureReason,
  Int32,
  Int32,
)

///|
/// Rank-specific authority to drain one survivor after group invalidation.
#valtype
pub struct RankDrainLease(RankGroupOwner, UInt64, Int32)

///|
/// Payload-free survivor drain result suitable for fixed scalar framing.
#valtype
pub struct RankDrainAck(UInt64, UInt64, Int32, Int32)
