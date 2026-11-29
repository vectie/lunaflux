///|
/// Stable model-family identity used only during startup admission.
///
/// Runtime scheduling and KV ownership consume an admitted model plan and do
/// not inspect this value.
#derive(Debug, Eq)
pub(all) enum ModelFamilyId {
  Llama
  Mistral
  Qwen3
  DeepSeekV4
  MiniMaxH3
  Glm53
}

///|
/// Top-level execution topology required by a model family.
#derive(Debug, Eq)
pub(all) enum ModelWorkload {
  DecoderOnlyText
  MultimodalConditionalGeneration
  AudioVideoDiffusion
}

///|
/// Architecture-neutral semantic capabilities that a model plan/backend may
/// implement. These are startup capability names, never kernel IDs or request-
/// path dispatch tags.
#derive(Debug, Eq)
pub(all) enum ModelSemanticCapability {
  DenseCausalAttention
  QueryKeyRmsNorm
  MixtureOfExperts
  MultiTokenPrediction
  HyperConnections
  CompressedSparseAttention
  HeavilyCompressedAttention
  DynamicSparseAttention
  LinearRecurrentAttention
  VisionEncoder
  MultimodalProjection
  DiffusionDenoising
  VideoVae
  AudioVae
  ReferenceConditioning
  TextConditioningEncoder
}

///|
/// Invalid construction of a startup-only family capability contract.
#derive(Debug, Eq)
pub(all) suberror FamilyContractError {
  EmptyArchitecture
  EmptyModelType
  InvalidSchemaVersion
  DuplicateCapability(ModelSemanticCapability)
}

///|
/// Immutable requirements for one exact, versioned model-family profile.
#derive(Debug, Eq)
pub struct ModelFamilyRequirements {
  priv family : ModelFamilyId
  priv architecture : String
  priv model_type : String
  priv schema_version : Int32
  priv workload : ModelWorkload
  priv capabilities : ReadOnlyArray[ModelSemanticCapability]
}

///|
/// Immutable set of semantic capabilities supplied by one execution backend.
#derive(Debug, Eq)
pub struct ModelBackendCapabilities {
  priv supported : FixedArray[Bool]
}

///|
/// Result of joining a family profile with one semantic backend declaration at
/// startup. This is not artifact, device, or execution readiness.
#derive(Debug, Eq)
pub(all) enum ModelFamilyAdmission {
  SemanticCapabilitiesAvailable(ModelFamilyRequirements)
  MissingCapabilities(
    ModelFamilyRequirements,
    ReadOnlyArray[ModelSemanticCapability],
  )
}
