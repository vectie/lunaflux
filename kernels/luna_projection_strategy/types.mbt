///|
#derive(Debug, Eq)
pub(all) enum ProjectionSemanticFamily {
  Qkv
  Dense
  GatedMlp
  LanguageModelHead
}

///|
pub extend ProjectionSemanticFamily with @moonbitlang/core/debug.Debug::{
  to_repr,
}

///|
pub extend ProjectionSemanticFamily with Eq::{not_equal, equal}

///|
#derive(Debug, Eq)
pub(all) enum ProjectionPhase {
  Decode
  Prefill
}

///|
pub extend ProjectionPhase with @moonbitlang/core/debug.Debug::{to_repr}

///|
pub extend ProjectionPhase with Eq::{not_equal, equal}

///|
/// Backend-neutral execution classes. Device instruction names belong in lowering.
#derive(Debug, Eq)
pub(all) enum ProjectionKernelClass {
  ScalarTile
  SubgroupGemv
  MatrixTile
}

///|
pub extend ProjectionKernelClass with @moonbitlang/core/debug.Debug::{to_repr}

///|
pub extend ProjectionKernelClass with Eq::{not_equal, equal}

///|
/// Backend-neutral workload class. Backends lower the selected class to their
/// own SIMD, subgroup, matrix, or library implementation.
#derive(Debug, Eq)
pub(all) enum ProjectionStrategyClass {
  DecodeGemv
  SmallRowTiledGemm
  LargeRowTiledGemm
}

///|
pub extend ProjectionStrategyClass with @moonbitlang/core/debug.Debug::{to_repr}

///|
pub extend ProjectionStrategyClass with Eq::{not_equal, equal}

///|
#derive(Debug, Eq)
pub(all) enum ProjectionNumericType {
  ProjectionBFloat16
  ProjectionFloat16
  ProjectionFloat32
  ProjectionSignedInt8
  ProjectionFloat8
}

///|
pub extend ProjectionNumericType with @moonbitlang/core/debug.Debug::{to_repr}

///|
pub extend ProjectionNumericType with Eq::{not_equal, equal}

///|
#derive(Debug, Eq)
pub(all) enum ProjectionSelectionSource {
  OfflineAutotune
  StaticFallback
}

///|
pub extend ProjectionSelectionSource with @moonbitlang/core/debug.Debug::{
  to_repr,
}

///|
pub extend ProjectionSelectionSource with Eq::{not_equal, equal}

///|
#derive(Debug, Eq)
pub(all) enum ProjectionStrategyRule {
  Shape
  Capability
  Bucket
  Measurement
  Candidate
  Backend
  Target
  Duplicate
  Conflict
}

///|
pub extend ProjectionStrategyRule with @moonbitlang/core/debug.Debug::{to_repr}

///|
pub extend ProjectionStrategyRule with Eq::{not_equal, equal}

///|
#derive(Debug, Eq)
pub(all) suberror ProjectionStrategyError {
  InvalidProjectionStrategy(ProjectionStrategyRule)
}

///|
pub extend ProjectionStrategyError with @moonbitlang/core/debug.Debug::{to_repr}

///|
pub extend ProjectionStrategyError with Eq::{not_equal, equal}

///|
#derive(Debug, Eq)
pub struct ProjectionShape {
  priv family : ProjectionSemanticFamily
  priv input_width : Int32
  priv output_width : Int32
  priv intermediate_width : Int32
}

///|
pub extend ProjectionShape with @moonbitlang/core/debug.Debug::{to_repr}

///|
pub extend ProjectionShape with Eq::{not_equal, equal}

///|
#derive(Debug, Eq)
pub struct ProjectionTile {
  priv rows : Int32
  priv columns : Int32
  priv reduction : Int32
}

///|
pub extend ProjectionTile with @moonbitlang/core/debug.Debug::{to_repr}

///|
pub extend ProjectionTile with Eq::{not_equal, equal}

///|
#derive(Debug, Eq)
pub struct ProjectionCapabilities {
  priv subgroup_width : Int32
  priv matrix_tile : ProjectionTile?
}

///|
pub extend ProjectionCapabilities with @moonbitlang/core/debug.Debug::{to_repr}

///|
pub extend ProjectionCapabilities with Eq::{not_equal, equal}

///|
#derive(Debug, Eq)
pub struct ProjectionBackendId {
  priv stable_name : String
}

///|
pub extend ProjectionBackendId with @moonbitlang/core/debug.Debug::{to_repr}

///|
pub extend ProjectionBackendId with Eq::{not_equal, equal}

///|
#derive(Debug, Eq)
pub struct ProjectionTargetId {
  priv stable_name : String
}

///|
pub extend ProjectionTargetId with @moonbitlang/core/debug.Debug::{to_repr}

///|
pub extend ProjectionTargetId with Eq::{not_equal, equal}

///|
#derive(Debug, Eq)
pub struct ProjectionStrategy {
  priv stable_id : Int32
  priv phase : ProjectionPhase
  priv strategy_class : ProjectionStrategyClass
  priv kernel_class : ProjectionKernelClass
  priv row_bucket : Int32
  priv tile : ProjectionTile
  priv output_tiles_per_workgroup : Int32
  priv input_residency : ProjectionInputResidency
}

///|
pub extend ProjectionStrategy with @moonbitlang/core/debug.Debug::{to_repr}

///|
pub extend ProjectionStrategy with Eq::{not_equal, equal}

///|
#derive(Debug, Eq)
pub struct ProjectionDispatchPlan {
  priv shape : ProjectionShape
  priv decode : ProjectionStrategy
  priv prefill : ProjectionStrategy
}

///|
pub extend ProjectionDispatchPlan with @moonbitlang/core/debug.Debug::{to_repr}

///|
pub extend ProjectionDispatchPlan with Eq::{not_equal, equal}

///|
#derive(Debug, Eq)
pub struct ProjectionAutotuneKey {
  priv backend : ProjectionBackendId
  priv target : ProjectionTargetId
  priv numeric_type : ProjectionNumericType
  priv shape : ProjectionShape
  priv strategy : ProjectionStrategy
}

///|
pub extend ProjectionAutotuneKey with @moonbitlang/core/debug.Debug::{to_repr}

///|
pub extend ProjectionAutotuneKey with Eq::{not_equal, equal}

///|
/// One offline measurement. Runtime request handling never benchmarks.
#derive(Debug, Eq)
pub struct ProjectionAutotuneRecord {
  priv key : ProjectionAutotuneKey
  priv median_latency_ns : Int64
  priv sample_count : Int32
}

///|
pub extend ProjectionAutotuneRecord with @moonbitlang/core/debug.Debug::{
  to_repr,
}

///|
pub extend ProjectionAutotuneRecord with Eq::{not_equal, equal}

///|
#valtype
pub struct ProjectionSelectedStrategy {
  priv strategy : ProjectionStrategy
  priv source : ProjectionSelectionSource
}

///|
/// Startup-built constant-time dispatch table. Request-time selection performs
/// only bounds checks, a fixed comparison ladder, and one FixedArray lookup.
pub struct ProjectionRuntimeDispatch {
  priv backend : ProjectionBackendId
  priv target : ProjectionTargetId
  priv numeric_type : ProjectionNumericType
  priv shape : ProjectionShape
  priv maximum_rows : Int32
  priv slots : FixedArray[ProjectionSelectedStrategy]
}
