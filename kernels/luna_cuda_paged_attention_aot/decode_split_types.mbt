///|
/// Deterministic two-stage decode split-K CUDA candidate.
///
/// The candidate alone is not manifest bindable. Production binding is a
/// separate startup join against an exact ordered multi-launch contract.
#derive(Debug, Eq)
pub struct PagedAttentionDecodeSplitCudaBundle {
  priv compiler_readonly : Bool
  priv dispatch_plan : @luna_attention_strategy.AttentionDispatchPlan
  priv workspace_plan : @luna_attention_strategy.AttentionDecodeWorkspacePlan
  priv target : @catalog.DeviceTarget
  priv operation_id : @plan.OperationId
  priv profile : @launch_contract.PagedKernelProfile
  priv layout : @device_layout.DeviceKvLayout
  priv query_heads : Int32
  priv kv_heads : Int32
  priv head_dimension : Int32
  priv tokens_per_page : Int32
  priv page_stride_bytes : Int64
  priv physical_page_capacity : Int64
  priv operands : ReadOnlyArray[@launch_contract.AotOperand]
  priv partial_entry_point_id : @catalog.AotKernelEntryPointId
  priv merge_entry_point_id : @catalog.AotKernelEntryPointId
  priv compiler : @luna_specialization.LunaCompilerPolicy
  priv partial_function_symbol : String
  priv merge_function_symbol : String
  priv partial_dimensions : @launch_contract.AotLaunchDimensions
  priv merge_dimensions : @launch_contract.AotLaunchDimensions
  priv source : Bytes
  priv source_digest : PagedAttentionCudaSourceDigest
  priv recipe : Bytes
  priv recipe_digest : PagedAttentionCudaRecipeDigest
}

///|
/// Exact post-compile startup join for the two-stage decode path. The legacy
/// single-launch manifest binding remains an independent ABI.
#derive(Debug, Eq)
pub struct PagedAttentionDecodeSplitManifestCudaBinding {
  priv candidate : PagedAttentionDecodeSplitCudaBundle
  priv contract : @luna_attention_multilaunch_contract.AttentionDecodeMultiLaunchContract
  priv module_bytes : Bytes
  priv binding_record : Bytes
  priv binding_digest : PagedAttentionManifestBindingDigest
}

///|
/// Startup-only runtime binding for one reusable decode split-K module.
/// Unlike the offline candidate binding, this record carries no compiler or
/// source recipe: those identities were consumed by the digest-pinned runtime
/// bundle before this exact model operation and launch contract are joined.
#derive(Debug, Eq)
pub struct PagedAttentionDecodeSplitRuntimeCudaBinding {
  priv compiler_readonly : Bool
  priv blockwise_readonly : Bool
  priv operation_id : @plan.OperationId
  priv profile : @launch_contract.PagedKernelProfile
  priv layout : @device_layout.DeviceKvLayout
  priv target : @catalog.DeviceTarget
  priv contract : @luna_attention_multilaunch_contract.AttentionDecodeMultiLaunchContract
  priv module_bytes : Bytes
}

///|
pub fn PagedAttentionDecodeSplitCudaBundle::dispatch_plan(
  self : PagedAttentionDecodeSplitCudaBundle,
) -> @luna_attention_strategy.AttentionDispatchPlan {
  self.dispatch_plan
}

///|
pub fn PagedAttentionDecodeSplitCudaBundle::workspace_plan(
  self : PagedAttentionDecodeSplitCudaBundle,
) -> @luna_attention_strategy.AttentionDecodeWorkspacePlan {
  self.workspace_plan
}

///|
pub fn PagedAttentionDecodeSplitCudaBundle::target(
  self : PagedAttentionDecodeSplitCudaBundle,
) -> @catalog.DeviceTarget {
  self.target
}

///|
pub fn PagedAttentionDecodeSplitCudaBundle::operation_id(
  self : PagedAttentionDecodeSplitCudaBundle,
) -> @plan.OperationId {
  self.operation_id
}

///|
pub fn PagedAttentionDecodeSplitCudaBundle::profile(
  self : PagedAttentionDecodeSplitCudaBundle,
) -> @launch_contract.PagedKernelProfile {
  self.profile
}

///|
pub fn PagedAttentionDecodeSplitCudaBundle::device_kv_layout(
  self : PagedAttentionDecodeSplitCudaBundle,
) -> @device_layout.DeviceKvLayout {
  self.layout
}

///|
pub fn PagedAttentionDecodeSplitCudaBundle::query_heads(
  self : PagedAttentionDecodeSplitCudaBundle,
) -> Int32 {
  self.query_heads
}

///|
pub fn PagedAttentionDecodeSplitCudaBundle::kv_heads(
  self : PagedAttentionDecodeSplitCudaBundle,
) -> Int32 {
  self.kv_heads
}

///|
pub fn PagedAttentionDecodeSplitCudaBundle::head_dimension(
  self : PagedAttentionDecodeSplitCudaBundle,
) -> Int32 {
  self.head_dimension
}

///|
pub fn PagedAttentionDecodeSplitCudaBundle::tokens_per_page(
  self : PagedAttentionDecodeSplitCudaBundle,
) -> Int32 {
  self.tokens_per_page
}

///|
pub fn PagedAttentionDecodeSplitCudaBundle::page_stride_bytes(
  self : PagedAttentionDecodeSplitCudaBundle,
) -> Int64 {
  self.page_stride_bytes
}

///|
pub fn PagedAttentionDecodeSplitCudaBundle::physical_page_capacity(
  self : PagedAttentionDecodeSplitCudaBundle,
) -> Int64 {
  self.physical_page_capacity
}

///|
pub fn PagedAttentionDecodeSplitCudaBundle::operands(
  self : PagedAttentionDecodeSplitCudaBundle,
) -> ReadOnlyArray[@launch_contract.AotOperand] {
  self.operands
}

///|
pub fn PagedAttentionDecodeSplitCudaBundle::entry_point_ids(
  self : PagedAttentionDecodeSplitCudaBundle,
) -> (@catalog.AotKernelEntryPointId, @catalog.AotKernelEntryPointId) {
  (self.partial_entry_point_id, self.merge_entry_point_id)
}

///|
pub fn PagedAttentionDecodeSplitCudaBundle::compiler_policy(
  self : PagedAttentionDecodeSplitCudaBundle,
) -> @luna_specialization.LunaCompilerPolicy {
  self.compiler
}

///|
pub fn PagedAttentionDecodeSplitCudaBundle::function_symbols(
  self : PagedAttentionDecodeSplitCudaBundle,
) -> (String, String) {
  (self.partial_function_symbol, self.merge_function_symbol)
}

///|
pub fn PagedAttentionDecodeSplitCudaBundle::launch_dimensions(
  self : PagedAttentionDecodeSplitCudaBundle,
) -> (
  @launch_contract.AotLaunchDimensions,
  @launch_contract.AotLaunchDimensions,
) {
  (self.partial_dimensions, self.merge_dimensions)
}

///|
pub fn PagedAttentionDecodeSplitCudaBundle::source_bytes(
  self : PagedAttentionDecodeSplitCudaBundle,
) -> Bytes {
  self.source
}

///|
pub fn PagedAttentionDecodeSplitCudaBundle::source_digest(
  self : PagedAttentionDecodeSplitCudaBundle,
) -> PagedAttentionCudaSourceDigest {
  self.source_digest
}

///|
pub fn PagedAttentionDecodeSplitCudaBundle::recipe_bytes(
  self : PagedAttentionDecodeSplitCudaBundle,
) -> Bytes {
  self.recipe
}

///|
pub fn PagedAttentionDecodeSplitCudaBundle::recipe_digest(
  self : PagedAttentionDecodeSplitCudaBundle,
) -> PagedAttentionCudaRecipeDigest {
  self.recipe_digest
}

///|
pub fn PagedAttentionDecodeSplitCudaBundle::manifest_bindable(
  _self : PagedAttentionDecodeSplitCudaBundle,
) -> Bool {
  false
}

///|
pub fn PagedAttentionDecodeSplitManifestCudaBinding::candidate(
  self : PagedAttentionDecodeSplitManifestCudaBinding,
) -> PagedAttentionDecodeSplitCudaBundle {
  self.candidate
}

///|
pub fn PagedAttentionDecodeSplitManifestCudaBinding::contract(
  self : PagedAttentionDecodeSplitManifestCudaBinding,
) -> @luna_attention_multilaunch_contract.AttentionDecodeMultiLaunchContract {
  self.contract
}

///|
pub fn PagedAttentionDecodeSplitManifestCudaBinding::binding_record_bytes(
  self : PagedAttentionDecodeSplitManifestCudaBinding,
) -> Bytes {
  self.binding_record
}

///|
pub fn PagedAttentionDecodeSplitManifestCudaBinding::module_bytes(
  self : PagedAttentionDecodeSplitManifestCudaBinding,
) -> Bytes {
  self.module_bytes
}

///|
pub fn PagedAttentionDecodeSplitManifestCudaBinding::binding_digest(
  self : PagedAttentionDecodeSplitManifestCudaBinding,
) -> PagedAttentionManifestBindingDigest {
  self.binding_digest
}

///|
pub fn PagedAttentionDecodeSplitManifestCudaBinding::manifest_bindable(
  _self : PagedAttentionDecodeSplitManifestCudaBinding,
) -> Bool {
  true
}

///|
pub fn PagedAttentionDecodeSplitRuntimeCudaBinding::operation_id(
  self : PagedAttentionDecodeSplitRuntimeCudaBinding,
) -> @plan.OperationId {
  self.operation_id
}

///|
pub fn PagedAttentionDecodeSplitRuntimeCudaBinding::profile(
  self : PagedAttentionDecodeSplitRuntimeCudaBinding,
) -> @launch_contract.PagedKernelProfile {
  self.profile
}

///|
pub fn PagedAttentionDecodeSplitRuntimeCudaBinding::device_kv_layout(
  self : PagedAttentionDecodeSplitRuntimeCudaBinding,
) -> @device_layout.DeviceKvLayout {
  self.layout
}

///|
pub fn PagedAttentionDecodeSplitRuntimeCudaBinding::target(
  self : PagedAttentionDecodeSplitRuntimeCudaBinding,
) -> @catalog.DeviceTarget {
  self.target
}

///|
pub fn PagedAttentionDecodeSplitRuntimeCudaBinding::contract(
  self : PagedAttentionDecodeSplitRuntimeCudaBinding,
) -> @luna_attention_multilaunch_contract.AttentionDecodeMultiLaunchContract {
  self.contract
}

///|
pub fn PagedAttentionDecodeSplitRuntimeCudaBinding::module_bytes(
  self : PagedAttentionDecodeSplitRuntimeCudaBinding,
) -> Bytes {
  self.module_bytes
}

///|
pub fn PagedAttentionDecodeSplitRuntimeCudaBinding::manifest_bindable(
  _self : PagedAttentionDecodeSplitRuntimeCudaBinding,
) -> Bool {
  true
}

///|
/// Erases offline-only candidate metadata after its exact manifest join.
pub fn PagedAttentionDecodeSplitManifestCudaBinding::runtime_binding(
  self : PagedAttentionDecodeSplitManifestCudaBinding,
) -> PagedAttentionDecodeSplitRuntimeCudaBinding {
  {
    operation_id: self.candidate.operation_id,
    profile: self.candidate.profile,
    layout: self.candidate.layout,
    target: self.candidate.target,
    contract: self.contract,
    module_bytes: self.module_bytes,
    compiler_readonly: self.candidate.compiler_readonly,
    blockwise_readonly: false,
  }
}

///|
/// True only for the V2 compiler read-only split ABI. Startup uses this to
/// resolve the measured dispatch policy without examining source or symbols
/// during token execution.
pub fn PagedAttentionDecodeSplitRuntimeCudaBinding::is_compiler_readonly(
  self : PagedAttentionDecodeSplitRuntimeCudaBinding,
) -> Bool {
  self.compiler_readonly
}

///|
pub fn PagedAttentionDecodeSplitRuntimeCudaBinding::is_blockwise_readonly(
  self : PagedAttentionDecodeSplitRuntimeCudaBinding,
) -> Bool {
  self.blockwise_readonly
}
