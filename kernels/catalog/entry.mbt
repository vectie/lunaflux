///|
/// One immutable exact-match catalog entry.
#derive(Debug, Eq)
pub struct CatalogEntry {
  priv semantic_version : KernelSemanticVersion
  priv operation_kind : @plan.OperationKind
  priv operation_shape : @plan.OperationShape
  priv capability : @plan.KernelCapabilityId
  priv compute_major : Int32
  priv compute_minor : Int32
  priv implementation : KernelImplementationId
  priv workspace_bytes : Int64
  priv workspace_alignment : Int64
  priv execution_semantics : KernelExecutionSemantics?
  priv operation_execution_digest : @numeric_contract.OperationExecutionDigest?
  priv aot_entry_point : AotKernelEntryPoint?
}

///|
fn is_power_of_two(value : Int64) -> Bool {
  if value <= 0L {
    return false
  }
  for remaining = value; remaining % 2L == 0L; {
    continue remaining / 2L
  } nobreak {
    remaining == 1L
  }
}

///|
fn vendor_implementation_is_legal(
  operation_kind : @plan.OperationKind,
  implementation : KernelImplementationId,
) -> Bool {
  match implementation {
    VendorBf16GemmImplicitHeuristicV1 =>
      operation_kind is (OutputProjection | LanguageModelHead)
    ContentAddressedAot(_) => true
  }
}

///|
fn vendor_workspace_is_legal(
  implementation : KernelImplementationId,
  workspace_bytes : Int64,
  workspace_alignment : Int64,
) -> Bool {
  match implementation {
    VendorBf16GemmImplicitHeuristicV1 =>
      workspace_bytes == 0L || workspace_alignment == 256L
    ContentAddressedAot(_) => true
  }
}

///|
fn operation_shape_is_legal(
  operation_kind : @plan.OperationKind,
  operation_shape : @plan.OperationShape,
) -> Bool {
  match (operation_kind, operation_shape) {
    (Embedding, EmbeddingShape(_)) => true
    (RmsNorm, NormalizationShape(_)) => true
    (QkRmsNorm, QkNormalizationShape(_)) => true
    (QkvProjection | OutputProjection | LanguageModelHead, ProjectionShape(_)) =>
      true
    (RotaryEmbedding, RotaryShape(_)) => true
    (CausalAttention, AttentionShape(_)) => true
    (ResidualAdd, ElementwiseShape(_)) => true
    (GatedMlp, GatedMlpShape(_)) => true
    _ => false
  }
}

///|
fn operation_capability_is_legal(
  semantic_version : KernelSemanticVersion,
  operation_kind : @plan.OperationKind,
  capability : @plan.KernelCapabilityId,
) -> Bool {
  let expected = match operation_kind {
    Embedding => @plan.KernelCapabilityId::embedding_lookup()
    RmsNorm => @plan.KernelCapabilityId::rms_norm()
    QkRmsNorm => @plan.KernelCapabilityId::qk_rms_norm()
    QkvProjection => @plan.KernelCapabilityId::qkv_projection()
    RotaryEmbedding =>
      if semantic_version == KernelSemanticVersion::v3() ||
        semantic_version == KernelSemanticVersion::v4() {
        @plan.KernelCapabilityId::positioned_rotary_embedding()
      } else {
        @plan.KernelCapabilityId::rotary_embedding()
      }
    CausalAttention =>
      if semantic_version == KernelSemanticVersion::v3() ||
        semantic_version == KernelSemanticVersion::v4() {
        @plan.KernelCapabilityId::paged_causal_attention()
      } else {
        @plan.KernelCapabilityId::causal_attention()
      }
    OutputProjection | LanguageModelHead =>
      @plan.KernelCapabilityId::dense_projection()
    ResidualAdd => @plan.KernelCapabilityId::residual_add()
    GatedMlp => @plan.KernelCapabilityId::gated_mlp()
  }
  capability == expected
}

///|
pub fn CatalogEntry::new(
  semantic_version~ : KernelSemanticVersion,
  operation_kind~ : @plan.OperationKind,
  operation_shape~ : @plan.OperationShape,
  capability~ : @plan.KernelCapabilityId,
  compute_major~ : Int32,
  compute_minor~ : Int32,
  implementation~ : KernelImplementationId,
  workspace_bytes~ : Int64,
  workspace_alignment~ : Int64,
) -> CatalogEntry raise CatalogError {
  if semantic_version != KernelSemanticVersion::v1() {
    raise InvalidCatalog(UnsupportedSemanticVersion)
  }
  if compute_major <= 0 || compute_minor < 0 {
    raise InvalidCatalog(InvalidComputeCapability)
  }
  if workspace_bytes < 0L {
    raise InvalidCatalog(InvalidWorkspaceBytes)
  }
  if !is_power_of_two(workspace_alignment) || workspace_alignment > 65536L {
    raise InvalidCatalog(InvalidWorkspaceAlignment)
  }
  if !operation_shape_is_legal(operation_kind, operation_shape) {
    raise InvalidCatalog(OperationShapeMismatch)
  }
  if !operation_capability_is_legal(
      semantic_version, operation_kind, capability,
    ) {
    raise InvalidCatalog(OperationCapabilityMismatch)
  }
  if !vendor_implementation_is_legal(operation_kind, implementation) {
    raise InvalidCatalog(InvalidVendorImplementationKind)
  }
  if !vendor_workspace_is_legal(
      implementation, workspace_bytes, workspace_alignment,
    ) {
    raise InvalidCatalog(InvalidWorkspaceAlignment)
  }
  {
    semantic_version,
    operation_kind,
    operation_shape,
    capability,
    compute_major,
    compute_minor,
    implementation,
    workspace_bytes,
    workspace_alignment,
    execution_semantics: None,
    operation_execution_digest: None,
    aot_entry_point: None,
  }
}

///|
/// Constructs an exact catalog-v3 entry for paged-KV model execution.
///
/// Every operation, including stateless operations in a paged model, carries
/// an explicit execution-semantic record. This prevents v1 shape-only entries
/// from being mixed into a v3 catalog.
pub fn CatalogEntry::new_paged_v3(
  operation_kind~ : @plan.OperationKind,
  operation_shape~ : @plan.OperationShape,
  capability~ : @plan.KernelCapabilityId,
  execution_semantics~ : KernelExecutionSemantics,
  compute_major~ : Int32,
  compute_minor~ : Int32,
  implementation~ : KernelImplementationId,
  workspace_bytes~ : Int64,
  workspace_alignment~ : Int64,
) -> CatalogEntry raise CatalogError {
  let semantic_version = KernelSemanticVersion::v3()
  if compute_major <= 0 || compute_minor < 0 {
    raise InvalidCatalog(InvalidComputeCapability)
  }
  if workspace_bytes < 0L {
    raise InvalidCatalog(InvalidWorkspaceBytes)
  }
  if !is_power_of_two(workspace_alignment) || workspace_alignment > 65536L {
    raise InvalidCatalog(InvalidWorkspaceAlignment)
  }
  if !operation_shape_is_legal(operation_kind, operation_shape) {
    raise InvalidCatalog(OperationShapeMismatch)
  }
  if !operation_capability_is_legal(
      semantic_version, operation_kind, capability,
    ) {
    raise InvalidCatalog(OperationCapabilityMismatch)
  }
  if !paged_semantics_are_legal(operation_kind, execution_semantics) {
    raise InvalidCatalog(InvalidExecutionSemantics)
  }
  // The only vendor ABI is fixed-row and cannot consume live `StepCounts`.
  // Paged execution therefore remains content-addressed AOT only.
  if implementation is VendorBf16GemmImplicitHeuristicV1 {
    raise InvalidCatalog(InvalidVendorImplementationKind)
  }
  if !vendor_implementation_is_legal(operation_kind, implementation) {
    raise InvalidCatalog(InvalidVendorImplementationKind)
  }
  if !vendor_workspace_is_legal(
      implementation, workspace_bytes, workspace_alignment,
    ) {
    raise InvalidCatalog(InvalidWorkspaceAlignment)
  }
  {
    semantic_version,
    operation_kind,
    operation_shape,
    capability,
    compute_major,
    compute_minor,
    implementation,
    workspace_bytes,
    workspace_alignment,
    execution_semantics: Some(execution_semantics),
    operation_execution_digest: None,
    aot_entry_point: None,
  }
}

///|
pub fn CatalogEntry::semantic_version(
  self : CatalogEntry,
) -> KernelSemanticVersion {
  self.semantic_version
}

///|
pub fn CatalogEntry::operation_kind(self : CatalogEntry) -> @plan.OperationKind {
  self.operation_kind
}

///|
pub fn CatalogEntry::operation_shape(
  self : CatalogEntry,
) -> @plan.OperationShape {
  self.operation_shape
}

///|
pub fn CatalogEntry::capability(
  self : CatalogEntry,
) -> @plan.KernelCapabilityId {
  self.capability
}

///|
pub fn CatalogEntry::compute_major(self : CatalogEntry) -> Int32 {
  self.compute_major
}

///|
pub fn CatalogEntry::compute_minor(self : CatalogEntry) -> Int32 {
  self.compute_minor
}

///|
pub fn CatalogEntry::implementation(
  self : CatalogEntry,
) -> KernelImplementationId {
  self.implementation
}

///|
pub fn CatalogEntry::workspace_bytes(self : CatalogEntry) -> Int64 {
  self.workspace_bytes
}

///|
pub fn CatalogEntry::workspace_alignment(self : CatalogEntry) -> Int64 {
  self.workspace_alignment
}

///|
pub fn CatalogEntry::execution_semantics(
  self : CatalogEntry,
) -> KernelExecutionSemantics? {
  self.execution_semantics
}

///|
/// Exact numeric operation ABI for catalog v4; legacy entries return `None`.
pub fn CatalogEntry::operation_execution_digest(
  self : CatalogEntry,
) -> @numeric_contract.OperationExecutionDigest? {
  self.operation_execution_digest
}

///|
/// Exact content-addressed callable identity for catalog v4.
pub fn CatalogEntry::aot_entry_point(
  self : CatalogEntry,
) -> AotKernelEntryPoint? {
  self.aot_entry_point
}
