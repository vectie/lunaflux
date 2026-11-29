///|
/// Payload-safe rejection at the immutable joint diffusion I/O boundary.
#derive(Debug, Eq)
pub(all) suberror JointDiffusionIoPlanError {
  WorkflowNotAdmitted
  InvalidTextConditioning
  InvalidMediaDescriptor
  InvalidKeyframeConditioning
  InvalidReferenceConditioning
  InvalidOutputShape
  InvalidGuidancePolicy
  InvalidResultMetadata
  InvalidCancellationProgress
  InvalidPackedTimestepSelection
  InvalidPackedModalitySelection
  InvalidDistinctTimestepValues
}

///|
/// Text conditioning that has already been validated and tokenized upstream.
/// The digest identifies the exact normalized token payload; this package does
/// not own a tokenizer or raw prompt text.
#derive(Debug, Eq)
pub struct ValidatedTextConditioning {
  priv content_digest : @spec.ContentDigest
  priv token_count : Int32
}

///|
/// An image descriptor whose decoded pixels have already been validated.
#derive(Debug, Eq)
pub struct ValidatedImageInput {
  priv content_digest : @spec.ContentDigest
  priv height : Int32
  priv width : Int32
}

///|
/// A video descriptor whose decoded frames have already been validated.
#derive(Debug, Eq)
pub struct ValidatedVideoInput {
  priv content_digest : @spec.ContentDigest
  priv height : Int32
  priv width : Int32
  priv frame_count : Int32
  priv frames_per_second : Int32
}

///|
/// An audio descriptor whose decoded samples have already been validated.
#derive(Debug, Eq)
pub struct ValidatedAudioInput {
  priv content_digest : @spec.ContentDigest
  priv sample_count : Int64
  priv sample_rate : Int32
  priv channel_count : Int32
}

///|
/// Semantic position of a first/last-frame conditioning image.
#derive(Debug, Eq)
pub(all) enum JointKeyframePosition {
  FirstFrame
  LastFrame
}

///|
/// One positioned keyframe. Normalization canonicalizes first before last and
/// rejects duplicate positions.
#derive(Debug, Eq)
pub struct JointKeyframeConditioning {
  priv position : JointKeyframePosition
  priv image : ValidatedImageInput
}

///|
/// One ordered Ref2VA conditioning item. Array order is semantic and is bound
/// into request identity.
#derive(Debug, Eq)
pub(all) enum JointReferenceConditioning {
  ImageReference(ValidatedImageInput)
  VideoReference(ValidatedVideoInput)
  AudioReference(ValidatedAudioInput)
}

///|
/// Guidance policy admitted by the generic joint diffusion plan. Schema v1
/// plans are guidance-distilled and therefore admit exactly unit guidance.
#derive(Debug, Eq)
pub(all) enum JointGuidancePolicy {
  DistilledUnitGuidance
}

///|
/// Cancellation is observable only at stage boundaries. This is metadata, not
/// a scheduler or cancellation-token implementation.
#derive(Debug, Eq)
pub(all) enum JointCancellationPolicy {
  StageBoundaryCancellation
}

///|
/// Typed terminal cancellation reasons carried without transport payloads.
#derive(Debug, Eq)
pub(all) enum JointCancellationReason {
  CallerRequested
  DeadlineExceeded
  RuntimeShutdown
}

///|
/// Terminal metadata status. It does not contain encoded or decoded media.
#derive(Debug, Eq)
pub(all) enum JointDiffusionResultStatus {
  Succeeded
  Cancelled(JointCancellationReason)
}

///|
/// Immutable request-to-execution boundary for joint audio/video diffusion.
#derive(Debug, Eq)
pub struct JointDiffusionIoPlan {
  priv schema_version : Int32
  priv identity : @spec.ModelIdentity
  priv request_digest : @spec.PlanDigest
  priv workflow : @joint_diffusion_plan.JointDiffusionWorkflow
  priv text : ValidatedTextConditioning
  priv keyframes : ReadOnlyArray[JointKeyframeConditioning]
  priv references : ReadOnlyArray[JointReferenceConditioning]
  priv shape : @joint_diffusion_plan.JointDiffusionRequestShape
  priv video_latent_channels : Int32
  priv video_patch_temporal : Int32
  priv video_patch_height : Int32
  priv video_patch_width : Int32
  priv audio_latent_channels : Int32
  priv audio_sample_rate : Int32
  priv audio_output_channels : Int32
  priv seed : Int64
  priv guidance : JointGuidancePolicy
  priv cancellation : JointCancellationPolicy
  priv stage_count : Int32
}

///|
/// Digest-bound terminal result metadata. Exact output counts are present only
/// for success; cancellation records bounded completed-stage progress.
#derive(Debug, Eq)
pub struct JointDiffusionResultMetadata {
  priv identity : @spec.ModelIdentity
  priv request_digest : @spec.PlanDigest
  priv status : JointDiffusionResultStatus
  priv completed_stage_count : Int32
  priv video_frame_count : Int32?
  priv audio_sample_count : Int64?
}

///|
#derive(Debug, Eq)
pub struct JointPackedTimestepSelection {
  priv identity : @spec.ModelIdentity
  priv request_digest : @spec.PlanDigest
  priv digest : @spec.PlanDigest
  priv evaluation_index : Int32
  priv packed_row_count : Int32
  priv distinct_timestep_count : Int32
  priv indices : ReadOnlyArray[Int32]
}

///|
#derive(Debug, Eq)
pub struct JointPackedModalitySelection {
  priv identity : @spec.ModelIdentity
  priv request_digest : @spec.PlanDigest
  priv packed_timestep_digest : @spec.PlanDigest
  priv digest : @spec.PlanDigest
  priv packed_row_count : Int32
  priv video_indices : ReadOnlyArray[Int32]
  priv audio_indices : ReadOnlyArray[Int32]
}

///|
pub struct JointDistinctTimestepValues {
  priv identity : @spec.ModelIdentity
  priv request_digest : @spec.PlanDigest
  priv packed_timestep_digest : @spec.PlanDigest
  priv digest : @spec.PlanDigest
  priv values : ReadOnlyArray[Float]
}
