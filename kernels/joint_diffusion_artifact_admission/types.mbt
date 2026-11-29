///|
/// Bounded inert-admission failures. No module bytes or CUDA symbols are
/// copied into error payloads.
#derive(Debug, Eq)
pub(all) suberror JointDiffusionArtifactAdmissionError {
  InvalidLimit
  RequirementCountExceeded
  RequirementDigestMismatch(Int32)
  TargetMismatch(Int32)
  MissingLaunch(Int32)
  DuplicateLaunch(Int32)
  WrongOperation(Int32)
  WrongCapability(Int32)
  InvalidLaunchOperands(Int32)
  MissingEntryPoint(@catalog.AotKernelEntryPoint)
  DuplicateEntryPoint(@catalog.AotKernelEntryPoint)
  UnreferencedEntryPoint(@catalog.AotKernelEntryPoint)
  ArtifactSymbolFailure(@artifact.KernelArtifactError)
  MissingModule(@catalog.AotArtifactDigest)
  DuplicateModule(@catalog.AotArtifactDigest)
  UnreferencedModule(@catalog.AotArtifactDigest)
  EmptyModule(@catalog.AotArtifactDigest)
  ModuleTooLarge(@catalog.AotArtifactDigest)
  TotalModuleBytesExceeded
  ModuleDigestMismatch(@catalog.AotArtifactDigest)
  AdmissionEncodingTooLarge
  NoExecutionAuthority
}

///|
/// Absolute startup ceilings for the separate diffusion evidence vocabulary.
#derive(Debug, Eq)
pub struct JointDiffusionArtifactAdmissionLimits {
  priv maximum_requirements : Int32
  priv maximum_modules : Int32
  priv maximum_entry_points : Int32
  priv maximum_module_bytes : Int64
  priv maximum_total_module_bytes : Int64
  priv maximum_symbol_bytes : Int32
  priv maximum_operands_per_launch : Int32
}

///|
/// Immutable module snapshot. Existing artifact inputs keep their bytes
/// private behind decoder launch-contract admission, so diffusion admission
/// owns this narrow content-addressed input type.
pub struct JointDiffusionModuleInput {
  priv digest : @catalog.AotArtifactDigest
  priv module_bytes : Bytes
}

///|
/// Semantic launch operand vocabulary for joint diffusion AOT entry points.
#derive(Debug, Eq)
pub(all) enum JointDiffusionLaunchOperandRole {
  TokenIdsInput
  TextConditioningOutput
  KeyframeMediaInput
  OrderedReferenceMediaInput
  OrderedConditioningOutput
  VideoLatentInput
  AudioLatentInput
  VideoPredictionInput
  AudioPredictionInput
  FlowCoefficientsInput
  JointHiddenInput
  JointHiddenOutput
  ModelWeights
  VideoLatentOutput
  AudioLatentOutput
  VideoMediaOutput
  AudioMediaOutput
  Workspace
  ProjectionWeight
  ProjectionBias
  VideoHiddenInput
  AudioHiddenInput
  VideoPredictionOutput
  AudioPredictionOutput
  VideoFinalNormInput
  AudioFinalNormInput
  FinalNormWeight
  VideoFinalNormOutput
  AudioFinalNormOutput
  FinalAdaLnShiftInput
  FinalAdaLnScaleInput
  VideoF32HeadInput
  AudioF32HeadInput
  FinalAdaLnConditioningInput
  FinalAdaLnWeight
  FinalAdaLnBias
  FinalAdaLnShiftOutput
  FinalAdaLnScaleOutput
  PackedAdaLnShiftInput
  PackedAdaLnScaleInput
  VideoPackedRowIndices
  AudioPackedRowIndices
  VideoAdaLnShiftOutput
  VideoAdaLnScaleOutput
  AudioAdaLnShiftOutput
  AudioAdaLnScaleOutput
  DistinctTimestepValuesInput
  TimestepFrequencyRowsOutput
  TimestepMlpWeight1
  TimestepMlpBias1
  TimestepMlpWeight2
  TimestepMlpBias2
  TimestepEmbeddingRowsOutput
  TransformerMlpPackedGateUpWeight
  TransformerMlpDownWeight
  AttentionQueryWeight
  AttentionKeyWeight
  AttentionValueWeight
  AttentionOutputWeight
  AttentionQueryNormWeight
  AttentionKeyNormWeight
  AttentionRotaryCosInput
  AttentionRotarySinInput
  AttentionQueryBuffer
  AttentionKeyBuffer
  AttentionValueBuffer
  AttentionNormalizedQueryBuffer
  AttentionNormalizedKeyBuffer
  AttentionOutputBuffer
  VideoNormalizedLatentInput
  VideoLatentStandardDeviationInput
  VideoLatentMeanInput
  VideoDestandardizedLatentOutput
  AudioNormalizedLatentInput
  AudioLatentStandardDeviationInput
  AudioLatentMeanInput
  AudioDestandardizedLatentOutput
  AudioDecoderInputProjectionWeight
  AudioDecoderInputProjectionBias
  AudioDecoderInputProjectionOutput
  AudioDecoderConvPreWeightG
  AudioDecoderConvPreWeightV
  AudioDecoderConvPreBias
  AudioDecoderConvPreNormalizedWeightWorkspace
  AudioDecoderConvPreOutput
  AudioDecoderFirstUpsampleWeightG
  AudioDecoderFirstUpsampleWeightV
  AudioDecoderFirstUpsampleBias
  AudioDecoderFirstUpsampleNormalizedWeightWorkspace
  AudioDecoderFirstUpsampleOutput
  AudioDecoderFirstAmpAlpha
  AudioDecoderFirstAmpBeta
  AudioDecoderFirstAmpUpsampleFilter
  AudioDecoderFirstAmpDownsampleFilter
  AudioDecoderFirstAmpUpsampleWorkspace
  AudioDecoderFirstAmpActivatedWorkspace
  AudioDecoderFirstAmpActivationOutput
  AudioDecoderFirstAmpStageOutput
  AudioDecoderUpsampleTransitionWeightG
  AudioDecoderUpsampleTransitionWeightV
  AudioDecoderUpsampleTransitionBias
  AudioDecoderUpsampleTransitionNormalizedWeightWorkspace
  AudioDecoderUpsampleTransitionOutput
  AudioDecoderAmpAlpha
  AudioDecoderAmpBeta
  AudioDecoderAmpUpsampleFilter
  AudioDecoderAmpDownsampleFilter
  AudioDecoderAmpUpsampleWorkspace
  AudioDecoderAmpActivatedWorkspace
  AudioDecoderAmpActivationOutput
  AudioDecoderAmpStageOutput
  AudioDecoderUpsampleTransition2WeightG
  AudioDecoderUpsampleTransition2WeightV
  AudioDecoderUpsampleTransition2Bias
  AudioDecoderUpsampleTransition2NormalizedWeightWorkspace
  AudioDecoderUpsampleTransition2Output
  AudioDecoderAmpActivation2Output
}

///|
/// One exact ordered semantic operand with inert byte/alignment evidence.
#derive(Debug, Eq)
pub struct JointDiffusionLaunchOperand {
  priv role : JointDiffusionLaunchOperandRole
  priv byte_count : Int64
  priv alignment : Int64
}

///|
/// Untrusted evidence for one required semantic launch.
#derive(Debug, Eq)
pub struct JointDiffusionLaunchEvidenceInput {
  priv requirements_digest : @joint_diffusion_kernel_requirements.JointDiffusionKernelRequirementsDigest
  priv requirement_ordinal : Int32
  priv operation : @joint_diffusion_kernel_requirements.JointDiffusionSemanticOperation
  priv capability : @joint_diffusion_kernel_requirements.JointDiffusionAotCapability
  priv target : @catalog.DeviceTarget
  priv entry_point : @catalog.AotKernelEntryPoint
  priv dimensions : @launch_contract.AotLaunchDimensions
  priv operands : ReadOnlyArray[JointDiffusionLaunchOperand]
}

///|
/// One admitted immutable module, retained once by content digest.
pub struct JointDiffusionAdmittedModule {
  priv digest : @catalog.AotArtifactDigest
  priv module_bytes : Bytes
}

///|
/// One admitted stable entry-point identity and bounded CUDA symbol mapping.
#derive(Debug, Eq)
pub struct JointDiffusionAdmittedEntryPoint {
  priv identity : @catalog.AotKernelEntryPoint
  priv module_index : Int32
  priv function_symbol : String
}

///|
/// Exact admitted launch evidence in requirement order.
#derive(Debug, Eq)
pub struct JointDiffusionAdmittedLaunch {
  priv requirement_ordinal : Int32
  priv operation : @joint_diffusion_kernel_requirements.JointDiffusionSemanticOperation
  priv capability : @joint_diffusion_kernel_requirements.JointDiffusionAotCapability
  priv entry_point : @catalog.AotKernelEntryPoint
  priv dimensions : @launch_contract.AotLaunchDimensions
  priv operands : ReadOnlyArray[JointDiffusionLaunchOperand]
}

///|
/// Digest of requirements plus target, module, symbol, and launch evidence.
#derive(Debug, Eq)
pub struct JointDiffusionArtifactAdmissionDigest {
  priv hex : String
}

///|
/// This admission layer authenticates inert metadata only.
#derive(Debug, Eq)
pub(all) enum JointDiffusionArtifactAdmissionStatus {
  InertUnqualified
}

///|
/// Immutable inert admission result. It grants no loading or execution
/// authority and contains no device handle.
pub struct JointDiffusionArtifactAdmission {
  priv schema_version : Int32
  priv source_identity : @spec.ModelIdentity
  priv requirements_digest : @joint_diffusion_kernel_requirements.JointDiffusionKernelRequirementsDigest
  priv target : @catalog.DeviceTarget
  priv status : JointDiffusionArtifactAdmissionStatus
  priv digest : JointDiffusionArtifactAdmissionDigest
  priv modules : ReadOnlyArray[JointDiffusionAdmittedModule]
  priv entry_points : ReadOnlyArray[JointDiffusionAdmittedEntryPoint]
  priv launches : ReadOnlyArray[JointDiffusionAdmittedLaunch]
  priv total_module_bytes : Int64
}
