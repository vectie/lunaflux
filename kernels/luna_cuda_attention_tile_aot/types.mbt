///|
/// Explicit immutable input to the CUDA AOT compiler. Device discovery and
/// file/toolchain effects remain outside this value.
#derive(Debug, Eq)
pub struct CudaAttentionTileAotRequest {
  priv resource_budget : @luna_attention_tile_compiler.AttentionResourceBudget?
  priv register_observations : ReadOnlyArray[
    @luna_attention_tile_compiler.AttentionRegisterObservation,
  ]
  priv backend : @luna_attention_strategy.AttentionBackendId
  priv target_id : @luna_attention_strategy.AttentionTargetId
  priv problem : @luna_attention_strategy.AttentionCompileProblem
  priv capabilities : @luna_attention_strategy.AttentionCompilerCapabilities
  priv device_target : @catalog.DeviceTarget
  priv maximum_shared_memory_bytes : Int64
  priv abi : @luna_cuda_attention_tile_source.CudaPagedAttentionTileAbi
  priv symbol : String
  priv maximum_source_bytes : Int32
}

///|
#derive(Debug, Eq, Hash)
pub struct CudaAttentionTileAotDigest(String)

///|
#derive(Debug, Eq)
pub struct CudaAttentionTileAotCompilation {
  priv functional : @luna_attention_tile_compiler.ScheduledAttentionTileCompilation
  priv lowering : @luna_cuda_attention_tile_lowering.CudaAttentionTileLowering
  priv source : @luna_cuda_attention_tile_source.CudaAttentionTileSource
  priv canonical : Bytes
  priv digest : CudaAttentionTileAotDigest
}

///|
/// CUDA lowering of a backend-neutral functional Pareto frontier. Each
/// variant has a distinct stable symbol and can be assigned to an execution
/// graph bucket without runtime compilation.
#derive(Debug, Eq)
pub struct CudaAttentionTileAotFrontier {
  priv functional : @luna_attention_tile_compiler.AttentionTileCompilationFrontier
  priv selected : CudaAttentionTileAotCompilation
  priv variants : ReadOnlyArray[CudaAttentionTileAotCompilation]
  priv rejected : ReadOnlyArray[(Int32, CudaAttentionTileAotRule)]
  priv canonical : Bytes
  priv digest : CudaAttentionTileAotDigest
}

///|
#derive(Debug, Eq)
pub struct CudaPartitionedAttentionTileAotRequest {
  priv resource_budget : @luna_attention_tile_compiler.AttentionResourceBudget?
  priv register_observations : ReadOnlyArray[
    @luna_attention_tile_compiler.AttentionRegisterObservation,
  ]
  priv backend : @luna_attention_strategy.AttentionBackendId
  priv target_id : @luna_attention_strategy.AttentionTargetId
  priv problem : @luna_attention_strategy.AttentionCompileProblem
  priv capabilities : @luna_attention_strategy.AttentionCompilerCapabilities
  priv device_target : @catalog.DeviceTarget
  priv maximum_shared_memory_bytes : Int64
  priv abi : @luna_cuda_attention_tile_source.CudaPagedAttentionTileAbi
  priv partial_symbol : String
  priv merge_symbol : String
  priv maximum_workspace_bytes : Int64
  priv maximum_source_bytes : Int32
}

///|
#derive(Debug, Eq)
pub struct CudaPartitionedAttentionTileAotCompilation {
  priv functional : @luna_attention_tile_compiler.ScheduledAttentionTileCompilation
  priv lowering : @luna_cuda_attention_tile_lowering.CudaAttentionTileLowering
  priv source : @luna_cuda_attention_tile_source.CudaPartitionedAttentionTileSource
  priv canonical : Bytes
  priv digest : CudaAttentionTileAotDigest
}

///|
#derive(Debug, Eq)
pub struct CudaPartitionedAttentionTileAotVariant {
  priv parallel_workgroup_target : Int32
  priv compilation : CudaPartitionedAttentionTileAotCompilation
}

///|
/// CUDA lowering of the backend-neutral partition-parallelism frontier. All
/// source variants are emitted offline with disjoint symbols; runtime bucket
/// dispatch never compiles or rewrites them.
#derive(Debug, Eq)
pub struct CudaPartitionedAttentionTileAotFrontier {
  priv functional : @luna_attention_tile_compiler.AttentionPartitionedTileCompilationFrontier
  priv variants : ReadOnlyArray[CudaPartitionedAttentionTileAotVariant]
  priv canonical : Bytes
  priv digest : CudaAttentionTileAotDigest
}

///|
#derive(Debug, Eq)
pub(all) enum CudaAttentionTileAotRule {
  InvalidRequest
  FunctionalCompilation
  DeviceLowering
  SourceEmission
}

///|
#derive(Debug, Eq)
pub(all) suberror CudaAttentionTileAotError {
  InvalidCudaAttentionTileAot(CudaAttentionTileAotRule)
}
