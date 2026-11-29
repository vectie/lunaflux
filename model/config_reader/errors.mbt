///|
/// Stable selected-model configuration fields used by payload-safe errors.
#derive(Debug, Eq)
pub(all) enum ModelConfigField {
  Architectures
  ModelType
  VocabularySize
  HiddenSize
  IntermediateSize
  LayerCount
  AttentionHeadCount
  KvHeadCount
  ContextLength
  RopeTheta
  TorchDType
  TieWordEmbeddings
  RopeScaling
  SlidingWindow
  HiddenActivation
  RmsNormEpsilon
  AttentionBias
  AttentionDropout
  MlpBias
  HeadDimension
  PretrainingTensorParallelism
  MaxWindowLayers
  UseSlidingWindow
  InertMetadata
}

///|
/// Executable or remote-code metadata that is never admitted.
#derive(Debug, Eq)
pub(all) enum ExecutableField {
  AutoMap
  TrustRemoteCode
  CustomPipelines
}

///|
/// Bounded reasons why a selected-model field was rejected.
#derive(Debug, Eq)
pub(all) enum ModelConfigValueIssue {
  ExpectedString
  ExpectedInteger
  ExpectedNumber
  ExpectedBoolean
  ExpectedArray
  ExpectedNull
  InvalidArrayElement
  UnsupportedValue
}

///|
/// Payload-safe failures from selected-model architecture JSON admission.
///
/// Errors retain neither source text nor attacker-controlled field names or
/// values. All indices and limits are bounded by caller-supplied parse bounds.
#derive(Debug, Eq)
pub(all) suberror ModelConfigReaderError {
  InvalidByteLimit
  InvalidDepthLimit
  ByteLimitExceeded(limit~ : Int32)
  InvalidUtf8
  MalformedJson
  NonObjectRoot
  NestingLimitExceeded(limit~ : Int32)
  DuplicateField(depth~ : Int32, index~ : Int32)
  UnknownField(index~ : Int32)
  ExecutableMetadata(ExecutableField)
  MissingField(ModelConfigField)
  InvalidValue(
    field~ : ModelConfigField,
    issue~ : ModelConfigValueIssue,
    index~ : Int32,
  )
  Validation(@spec.ModelSpecError)
  Qwen3Validation(@qwen3_spec.Qwen3ModelSpecError)
}
