///|
#derive(Debug, Eq)
suberror Qwen3Bf16CandidateExportCliError {
  InvalidArguments
  ModelAdmission
  ModelRootCleanup
  CandidatePreparation
  ResidualFusionPreparation
  ResidualProductionPreparation
  QwenKvWritePreparation
  QwenIngressPreparation
  QwenReadOnlyPreparation
  QwenDecodeSplitPreparation
  QwenFusionMissing
  Publication
}

///|
fn candidate_export_error_name(
  error : Qwen3Bf16CandidateExportCliError,
) -> String {
  match error {
    InvalidArguments => "invalid-arguments"
    ModelAdmission => "model-admission"
    ModelRootCleanup => "model-root-cleanup"
    CandidatePreparation => "candidate-preparation"
    ResidualFusionPreparation => "residual-fusion-preparation"
    ResidualProductionPreparation => "residual-production-preparation"
    QwenKvWritePreparation => "qwen-kv-write-preparation"
    QwenIngressPreparation => "qwen-ingress-preparation"
    QwenReadOnlyPreparation => "qwen-readonly-preparation"
    QwenDecodeSplitPreparation => "qwen-decode-split-preparation"
    QwenFusionMissing => "qwen-fusion-missing"
    Publication => "publication"
  }
}

///|
fn fused_parallel_rule_name(
  rule : @luna_cuda_fused_parallel_aot.FusedParallelAotRule,
) -> String {
  match rule {
    Limits => "limits"
    Plan => "plan"
    Operation => "operation"
    OperationOrder => "operation-order"
    Shape => "shape"
    Profile => "profile"
    KvLayout => "kv-layout"
    DeviceTarget => "device-target"
    CompilerPolicy => "compiler-policy"
    ReferenceFallback => "reference-fallback"
    OperandOrder => "operand-order"
    OperandSize => "operand-size"
    OperandAlignment => "operand-alignment"
    StaticResources => "static-resources"
    Source => "source"
    Recipe => "recipe"
    Digest => "digest"
    CompileReceipt => "compile-receipt"
    CompiledArtifact => "compiled-artifact"
    Determinism => "determinism"
    KernelAbi => "kernel-abi"
    Evidence => "evidence"
    ObservationOrder => "observation-order"
    Correctness => "correctness"
    MicrobenchmarkWin => "microbenchmark-win"
  }
}

///|
fn fused_parallel_error_name(
  error : @luna_cuda_fused_parallel_aot.FusedParallelAotError,
) -> String {
  match error {
    FusedParallelInvalid(rule) => "invalid-" + fused_parallel_rule_name(rule)
    FusedParallelUnsupported(rule) =>
      "unsupported-" + fused_parallel_rule_name(rule)
    FusedParallelMismatch(rule) => "mismatch-" + fused_parallel_rule_name(rule)
    FusedParallelLimitExceeded(rule) =>
      "limit-exceeded-" + fused_parallel_rule_name(rule)
    FusedParallelOverflow(rule) => "overflow-" + fused_parallel_rule_name(rule)
  }
}

///|
priv struct Qwen3CandidateExportArguments {
  compute_major : Int32
  compute_minor : Int32
  model_root : String
  config_locator : String
  model_content_sha256 : String
  numeric_weights_locator : String
  numeric_weight_artifact_sha256 : String
  weight_route_manifest_sha256 : String
  toolchain_sha256 : String
  compiler_major : UInt32
  compiler_minor : UInt32
  compiler_patch : UInt32
  tokens_per_page : Int32
  total_page_count : Int32
  max_query_rows : Int32
  max_query_tokens : Int32
  max_page_table_entries : Int32
  absolute_new_output : String
  projection_tuning : @projection_tuning_file.ProjectionTuningInput?
  attention_tuning : (String, String, String)?
  attention_resources : (String, String, String)?
  projection_folds : (String, String, String)?
  decode_resources : (String, String, String)?
  decode_tuning : (String, String, String)?
  decode_chain_search : DecodeChainSearch?
  decode_chain_tuning : (String, String, String)?
  bind_decode_chain : Bool
  partitioned_resources : (String, String, String)?
  ingress_policy_records : (String, String, String)?
  ingress_policy_search : Bool
  step_rotary_cache : Bool
  prefill_approximate_exp2 : Bool
  ingress_shared_limit : Int64
  compiler_register_limit : Int32
  prefill_candidate : Int32?
  wide_prefill_candidate : Int32?
  decode_candidate : Int32?
  query_metadata : Bool
}

///|
struct DecodeChainSearch {
  rows : Int32
  history : Int32
  candidates : ReadOnlyArray[Int32]
  targets : ReadOnlyArray[Int32]
}
