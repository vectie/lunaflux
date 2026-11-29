///|
#derive(Debug, Eq)
pub(all) enum CudaAttentionComputePrimitive {
  CudaScalarFma
  CudaSubgroupShuffleDot
  CudaGroupedQuerySubgroupShuffleDot
  CudaGroupedQuerySplitSubgroupShuffleDot
  CudaGroupedQueryBlockwiseShuffleDot
  CudaMatrixMultiplyAccumulate
  CudaMatrixQkPvMultiplyAccumulate
}

///|
#derive(Debug, Eq)
pub(all) enum CudaAttentionCopyPrimitive {
  CudaDirectGlobalLoad
  CudaCooperativeSharedLoad
  CudaAsynchronousSharedLoad
}

///|
#derive(Debug, Eq, Hash)
pub struct CudaAttentionTileLoweringDigest(String)

///|
/// Concrete NVIDIA mapping. No value of this type may cross back into the
/// model, scheduler, generic attention strategy, or LunaTile semantic layers.
#derive(Debug, Eq)
pub struct CudaAttentionTileLowering {
  priv program_digest : @luna_attention_tile_ir.AttentionTileProgramDigest
  priv optimization_digest : @luna_attention_tile_optimizer.AttentionTileOptimizationDigest
  priv schedule_digest : @luna_attention_tile_schedule.AttentionTileScheduleDigest
  priv target : @catalog.DeviceTarget
  priv phase : @luna_attention_strategy.AttentionExecutionPhase
  priv compute : CudaAttentionComputePrimitive
  priv copy : CudaAttentionCopyPrimitive
  priv transfer_readiness : @luna_attention_tile_schedule.AttentionTransferReadiness
  priv grid_x : Int32
  priv grid_y : Int32
  priv key_value_partitions : Int32
  priv key_value_partition_grain : Int32
  priv block_threads : Int32
  priv query_tile : Int32
  priv key_value_tile : Int32
  priv head_dimension : Int32
  priv pipeline_stages : Int32
  priv vector_bytes : Int32
  priv shared_memory_bytes : Int64
  priv hoist_paged_key_value_page_lookup : Bool
  priv reuse_online_softmax_tile_storage : Bool
  priv factor_shared_key_query_map : Bool
  priv resident_output_fold : Bool
  priv query_owned_fragments : Bool
  priv prefill_fragments : CudaPrefillFragmentBinding?
  priv physical_program : Result[
    @luna_attention_tile_schedule.AttentionPhysicalProgram,
    @luna_attention_tile_schedule.AttentionTileScheduleRule,
  ]
  priv reads_dense_current_key_value : Bool
  priv affine_current_positions : Bool
  priv matrix_storage_layout : @luna_attention_tile_schedule.AttentionTileStorageLayout?
  priv canonical : Bytes
  priv digest : CudaAttentionTileLoweringDigest
}

///|
#derive(Debug, Eq)
pub(all) enum CudaAttentionTileLoweringRule {
  UnsupportedTarget
  UnsupportedCompute
  UnsupportedCopy
  InvalidOptimization
  InvalidLaunch
  SharedMemory
}

///|
#derive(Debug, Eq)
pub(all) suberror CudaAttentionTileLoweringError {
  InvalidCudaAttentionTileLowering(CudaAttentionTileLoweringRule)
}
