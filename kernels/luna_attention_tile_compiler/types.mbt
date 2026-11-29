///|
/// Every influence on strategy selection is an immutable request value.
/// Filesystem access, benchmarking, and device probing happen before this
/// functional compiler core is called.
#derive(Debug, Eq)
pub struct AttentionTileCompilerRequest {
  priv backend : @luna_attention_strategy.AttentionBackendId
  priv target : @luna_attention_strategy.AttentionTargetId
  priv problem : @luna_attention_strategy.AttentionCompileProblem
  priv capabilities : @luna_attention_strategy.AttentionCompilerCapabilities
  priv resource_budget : AttentionResourceBudget?
  priv register_observations : ReadOnlyArray[AttentionRegisterObservation]
  priv autotune_records : ReadOnlyArray[
    @luna_attention_strategy.AttentionAutotuneRecord,
  ]
}

///|
/// Phase-indexed compiler values keep later passes from consuming an
/// unselected or semantically unelaborated program.
#derive(Debug, Eq)
pub struct SelectedAttentionTileCompilation {
  priv request : AttentionTileCompilerRequest
  priv plan : @luna_attention_strategy.CompiledAttentionTilePlan
}

///|
#derive(Debug, Eq)
pub struct SemanticAttentionTileCompilation {
  priv selected : SelectedAttentionTileCompilation
  priv program : @luna_attention_tile_ir.AttentionTileProgram
}

///|
#derive(Debug, Eq)
pub struct OptimizedAttentionTileCompilation {
  priv semantic : SemanticAttentionTileCompilation
  priv optimization : @luna_attention_tile_optimizer.AttentionTileOptimization
}

///|
#derive(Debug, Eq, Hash)
pub struct AttentionTileCompilationDigest(String)

///|
#derive(Debug, Eq)
pub struct ScheduledAttentionTileCompilation {
  priv optimized : OptimizedAttentionTileCompilation
  priv schedule : @luna_attention_tile_schedule.AttentionTileSchedule
  priv canonical : Bytes
  priv digest : AttentionTileCompilationDigest
}

///|
/// Immutable legal kernel family for one semantic attention problem.
/// A later execution-graph compiler may choose among these variants for its
/// runtime buckets without rerunning semantic optimization or device probes.
#derive(Debug, Eq)
pub struct AttentionTileCompilationFrontier {
  priv selected : ScheduledAttentionTileCompilation
  priv variants : ReadOnlyArray[ScheduledAttentionTileCompilation]
  priv canonical : Bytes
  priv digest : AttentionTileCompilationDigest
}

///|
/// One immutable schedule variant in a partition-parallelism frontier.
/// `parallel_workgroup_target` is the portable resource-model input; the
/// resulting partition count is carried by the compiled schedule itself.
#derive(Debug, Eq)
pub struct AttentionPartitionedTileCompilationVariant {
  priv parallel_workgroup_target : Int32
  priv compilation : ScheduledAttentionTileCompilation
}

///|
/// A deterministic family of distinct partitioned online-softmax schedules.
/// It contains no measured winner: offline autotune or an execution-graph
/// bucket policy chooses among these immutable values before token execution.
#derive(Debug, Eq)
pub struct AttentionPartitionedTileCompilationFrontier {
  priv variants : ReadOnlyArray[AttentionPartitionedTileCompilationVariant]
  priv canonical : Bytes
  priv digest : AttentionTileCompilationDigest
}

///|
#derive(Debug, Eq)
pub(all) enum AttentionTileCompilerRule {
  StrategySelection
  SemanticElaboration
  FunctionalOptimization
  ScheduleDerivation
  ResourceFeedback
}

///|
#derive(Debug, Eq)
pub(all) suberror AttentionTileCompilerError {
  InvalidAttentionTileCompilation(AttentionTileCompilerRule)
}
