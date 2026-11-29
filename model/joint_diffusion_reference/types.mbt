///|
/// Independent counter domain used by latent initialization.
#derive(Debug, Eq)
pub(all) enum JointLatentRandomStream {
  ConditioningStream
  VideoLatentStream
  AudioLatentStream
}

///|
/// Projected row segment in the canonical packed transformer sequence.
#derive(Debug, Eq)
pub(all) enum JointPackedRowSegment {
  ConditioningRows
  VideoRows
  AudioRows
}

///|
/// Bounded correctness-reference failures. Payloads contain only bounded
/// indexes/counts or stable enum values, never user media or tensor contents.
#derive(Debug, Eq)
pub(all) suberror JointDiffusionReferenceError {
  InvalidPlanContract
  InvalidRequestShape
  InvalidSchedule
  InvalidConditioningDrawLimit
  InvalidRandomCounter(JointLatentRandomStream)
  ShapeProductOverflow
  InvalidConditioningRows
  InvalidProjectedRowCount(JointPackedRowSegment)
  PackedElementLimitExceeded
  StageMismatch(
    expected~ : @joint_diffusion_plan.JointDiffusionStageKind,
    actual~ : @joint_diffusion_plan.JointDiffusionStageKind,
  )
  RequiredStageCannotBeSkipped(@joint_diffusion_plan.JointDiffusionStageKind)
  StageMachineComplete
  StageMachineCancelled
  CompletedMachineCannotBeCancelled
}

///|
/// Normalized shifted Rectified Flow sigma sequence and plan-scaled model
/// timesteps. The terminal sigma has no corresponding denoiser call.
#derive(Debug, Eq)
pub struct ShiftedRectifiedFlowSchedule {
  priv latent : @joint_diffusion_plan.JointDiffusionLatentKind
  priv plan_digest : @spec.PlanDigest
  priv sigmas : ReadOnlyArray[Double]
  priv timesteps : ReadOnlyArray[Double]
}

///|
/// Stateless counter-based normal generator bound to one plan and request.
#derive(Debug, Eq)
pub struct CounterBasedJointLatentRng {
  priv plan_digest : @spec.PlanDigest
  priv key : UInt64
  priv conditioning_draw_limit : Int64
  priv video_draw_limit : Int64
  priv audio_draw_limit : Int64
}

///|
/// Canonical projected-row layout: conditioning, video, then audio. All three
/// projected segments share the denoiser hidden width.
#derive(Debug, Eq)
pub struct JointPackedRowLayout {
  priv plan_digest : @spec.PlanDigest
  priv hidden_width : Int32
  priv conditioning_rows : Int32
  priv video_rows : Int32
  priv audio_rows : Int32
  priv video_input_width : Int32
  priv audio_input_width : Int32
}

///|
/// Bounded materialized reference of projected packed rows.
#derive(Debug, Eq)
pub struct JointProjectedRows {
  priv layout : JointPackedRowLayout
  priv values : ReadOnlyArray[Double]
}

///|
/// Split copies of the three projected row segments.
#derive(Debug, Eq)
pub struct JointProjectedRowSplit {
  priv conditioning : ReadOnlyArray[Double]
  priv video : ReadOnlyArray[Double]
  priv audio : ReadOnlyArray[Double]
}

///|
/// Immutable bounded stage cursor over the exact plan stage sequence.
#derive(Debug, Eq)
pub struct JointDiffusionStageMachine {
  priv plan_digest : @spec.PlanDigest
  priv stages : ReadOnlyArray[@joint_diffusion_plan.JointDiffusionStage]
  priv next_index : Int32
  priv cancelled : Bool
}
