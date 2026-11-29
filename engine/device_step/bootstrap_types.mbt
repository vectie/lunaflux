///|
#derive(Debug, Eq)
pub(all) enum DeviceBootstrapRule {
  Capacity
  Identity
  DeviceOrdinal
  Target
  CatalogVersion
  Scope
  Artifact
  Blueprint
  RuntimeEnvelope
  CanonicalBytes
}

///|
#derive(Debug, Eq)
pub(all) suberror DeviceBootstrapError {
  InvalidBootstrap(DeviceBootstrapRule)
  BootstrapWire(@worker_wire.WorkerWireError)
}

///|
/// Bounded startup limits for canonical worker-bootstrap evidence.
pub struct DeviceBootstrapLimits {
  priv max_modules : Int32
  priv max_entry_points : Int32
  priv max_steps : Int32
  priv max_operands_per_step : Int32
  priv max_symbol_bytes : Int32
  priv max_canonical_bytes : Int32
}

///|
/// Immutable identity and bounded summary of one admitted device bootstrap.
pub struct DeviceWorkerBootstrapManifest {
  priv digest : @worker_wire.WorkerBootstrapDigest
  priv identity : @spec.ModelIdentity
  priv device_ordinal : Int32
  priv target : @catalog.DeviceTarget
  priv catalog_version : @catalog.CatalogVersion
  priv limits : DeviceStepLimits
  priv graph_memory : PagedGraphMemoryEvidence
  priv module_count : Int32
  priv entry_point_count : Int32
  priv step_count : Int32
}

///|
/// Inert digest-bound bootstrap-v3 evidence for production symmetric-I8.
///
/// This type can mint only the digest-bound worker protocol startup contract.
/// Loaded numeric-weight authority must still join this manifest and its
/// blueprint before executor preparation can publish a software owner.
#derive(Debug, Eq)
pub struct I8DeviceWorkerBootstrapManifestV3 {
  priv digest : @worker_wire.WorkerBootstrapDigest
  priv identity : @spec.ModelIdentity
  priv numeric_schema_digest : @numeric_contract.ModelNumericSchemaDigest
  priv i8_admission_digest : @i8_admission.I8InertKernelCapabilityAdmissionDigest
  priv device_numeric_digest : @device.DeviceNumericCapabilityDigest
  priv device_ordinal : Int32
  priv target : @catalog.DeviceTarget
  priv catalog_version : @catalog.CatalogVersion
  priv limits : DeviceStepLimits
  priv module_count : Int32
  priv entry_point_count : Int32
  priv step_count : Int32
}

///|
pub fn DeviceBootstrapLimits::new(
  max_modules~ : Int32,
  max_entry_points~ : Int32,
  max_steps~ : Int32,
  max_operands_per_step~ : Int32,
  max_symbol_bytes~ : Int32,
  max_canonical_bytes~ : Int32,
) -> DeviceBootstrapLimits raise DeviceBootstrapError {
  if max_modules <= 0 ||
    max_entry_points <= 0 ||
    max_steps <= 0 ||
    max_operands_per_step <= 0 ||
    max_symbol_bytes <= 0 ||
    max_canonical_bytes < 256 ||
    max_modules > 65536 ||
    max_entry_points > 65536 ||
    max_steps > 65536 ||
    max_operands_per_step > 256 ||
    max_symbol_bytes > 4096 ||
    max_canonical_bytes > 16777216 {
    raise InvalidBootstrap(Capacity)
  }
  {
    max_modules,
    max_entry_points,
    max_steps,
    max_operands_per_step,
    max_symbol_bytes,
    max_canonical_bytes,
  }
}

///|
pub fn DeviceWorkerBootstrapManifest::digest(
  self : DeviceWorkerBootstrapManifest,
) -> @worker_wire.WorkerBootstrapDigest {
  self.digest
}

///|
pub fn DeviceWorkerBootstrapManifest::identity(
  self : DeviceWorkerBootstrapManifest,
) -> @spec.ModelIdentity {
  self.identity
}

///|
/// Returns the exact ordinal within the device set visible to the worker
/// process. This value is not a persistent hardware UUID.
pub fn DeviceWorkerBootstrapManifest::device_ordinal(
  self : DeviceWorkerBootstrapManifest,
) -> Int32 {
  self.device_ordinal
}

///|
pub fn DeviceWorkerBootstrapManifest::target(
  self : DeviceWorkerBootstrapManifest,
) -> @catalog.DeviceTarget {
  self.target
}

///|
pub fn DeviceWorkerBootstrapManifest::catalog_version(
  self : DeviceWorkerBootstrapManifest,
) -> @catalog.CatalogVersion {
  self.catalog_version
}

///|
/// Returns the exact descriptor and scalar envelope included in the bootstrap
/// digest and required to contain the startup protocol envelopes.
pub fn DeviceWorkerBootstrapManifest::device_step_limits(
  self : DeviceWorkerBootstrapManifest,
) -> DeviceStepLimits {
  self.limits
}

///|
/// Returns the exact authenticated graph-memory availability and bound encoded
/// by this bootstrap admission.
pub fn DeviceWorkerBootstrapManifest::graph_memory_evidence(
  self : DeviceWorkerBootstrapManifest,
) -> PagedGraphMemoryEvidence {
  self.graph_memory
}

///|
pub fn DeviceWorkerBootstrapManifest::module_count(
  self : DeviceWorkerBootstrapManifest,
) -> Int32 {
  self.module_count
}

///|
pub fn DeviceWorkerBootstrapManifest::entry_point_count(
  self : DeviceWorkerBootstrapManifest,
) -> Int32 {
  self.entry_point_count
}

///|
pub fn DeviceWorkerBootstrapManifest::step_count(
  self : DeviceWorkerBootstrapManifest,
) -> Int32 {
  self.step_count
}

///|
/// Constructs the only process-startup contract for this admitted bootstrap.
pub fn DeviceWorkerBootstrapManifest::worker_startup_contract(
  self : DeviceWorkerBootstrapManifest,
  model_generation : @worker_protocol.ModelPlanGeneration,
  bootstrap_source_digest~ : @worker_wire.WorkerBootstrapSourceDigest,
  worker_limits : @worker_protocol.WorkerProtocolLimits,
  inference_limits : @inference.InferenceLimits,
  has_predecessor~ : Bool,
  predecessor_value~ : UInt64,
  streaming? : @streaming_ir.Capability,
  streaming_epoch~ : UInt64 = 1UL,
) -> @worker_wire.WorkerStartupContract raise DeviceBootstrapError {
  let device = self.limits
  if worker_limits.max_plan_rows() > device.max_rows() ||
    worker_limits.max_prefill_rows() > device.max_rows() ||
    worker_limits.max_decode_rows() > device.max_rows() ||
    worker_limits.max_plan_tokens() > device.max_tokens() ||
    worker_limits.max_plan_pages() > device.max_pages() ||
    worker_limits.max_sequence_tokens() > device.max_sequence_tokens() ||
    worker_limits.max_token_id() > device.max_token_id() ||
    inference_limits.max_context_tokens() > device.max_sequence_tokens() ||
    inference_limits.max_context_tokens() > worker_limits.max_sequence_tokens() ||
    inference_limits.max_token_id() > device.max_token_id() ||
    inference_limits.max_token_id() > worker_limits.max_token_id() {
    raise InvalidBootstrap(RuntimeEnvelope)
  }
  @worker_wire.WorkerStartupContract::new(
    streaming?,
    streaming_epoch~,
    identity=self.identity,
    bootstrap_digest=self.digest,
    bootstrap_source_digest~,
    device_ordinal=self.device_ordinal,
    model_generation_value=model_generation.value(),
    worker_limits~,
    inference_limits~,
    has_predecessor~,
    predecessor_value~,
  ) catch {
    error => raise BootstrapWire(error)
  }
}

///|
pub fn I8DeviceWorkerBootstrapManifestV3::digest(
  self : I8DeviceWorkerBootstrapManifestV3,
) -> @worker_wire.WorkerBootstrapDigest {
  self.digest
}

///|
pub fn I8DeviceWorkerBootstrapManifestV3::identity(
  self : I8DeviceWorkerBootstrapManifestV3,
) -> @spec.ModelIdentity {
  self.identity
}

///|
pub fn I8DeviceWorkerBootstrapManifestV3::numeric_schema_digest(
  self : I8DeviceWorkerBootstrapManifestV3,
) -> @numeric_contract.ModelNumericSchemaDigest {
  self.numeric_schema_digest
}

///|
pub fn I8DeviceWorkerBootstrapManifestV3::i8_admission_digest(
  self : I8DeviceWorkerBootstrapManifestV3,
) -> @i8_admission.I8InertKernelCapabilityAdmissionDigest {
  self.i8_admission_digest
}

///|
pub fn I8DeviceWorkerBootstrapManifestV3::device_numeric_digest(
  self : I8DeviceWorkerBootstrapManifestV3,
) -> @device.DeviceNumericCapabilityDigest {
  self.device_numeric_digest
}

///|
pub fn I8DeviceWorkerBootstrapManifestV3::device_ordinal(
  self : I8DeviceWorkerBootstrapManifestV3,
) -> Int32 {
  self.device_ordinal
}

///|
pub fn I8DeviceWorkerBootstrapManifestV3::target(
  self : I8DeviceWorkerBootstrapManifestV3,
) -> @catalog.DeviceTarget {
  self.target
}

///|
pub fn I8DeviceWorkerBootstrapManifestV3::catalog_version(
  self : I8DeviceWorkerBootstrapManifestV3,
) -> @catalog.CatalogVersion {
  self.catalog_version
}

///|
pub fn I8DeviceWorkerBootstrapManifestV3::device_step_limits(
  self : I8DeviceWorkerBootstrapManifestV3,
) -> DeviceStepLimits {
  self.limits
}

///|
pub fn I8DeviceWorkerBootstrapManifestV3::module_count(
  self : I8DeviceWorkerBootstrapManifestV3,
) -> Int32 {
  self.module_count
}

///|
pub fn I8DeviceWorkerBootstrapManifestV3::entry_point_count(
  self : I8DeviceWorkerBootstrapManifestV3,
) -> Int32 {
  self.entry_point_count
}

///|
pub fn I8DeviceWorkerBootstrapManifestV3::step_count(
  self : I8DeviceWorkerBootstrapManifestV3,
) -> Int32 {
  self.step_count
}

///|
/// Constructs the process-startup contract bound to this exact numeric-v3
/// bootstrap identity. This authorizes only worker protocol startup; loaded
/// weight joining and executor preparation remain separate mandatory gates.
pub fn I8DeviceWorkerBootstrapManifestV3::worker_startup_contract(
  self : I8DeviceWorkerBootstrapManifestV3,
  model_generation : @worker_protocol.ModelPlanGeneration,
  bootstrap_source_digest~ : @worker_wire.WorkerBootstrapSourceDigest,
  worker_limits : @worker_protocol.WorkerProtocolLimits,
  inference_limits : @inference.InferenceLimits,
  has_predecessor~ : Bool,
  predecessor_value~ : UInt64,
  streaming? : @streaming_ir.Capability,
  streaming_epoch~ : UInt64 = 1UL,
) -> @worker_wire.WorkerStartupContract raise DeviceBootstrapError {
  let device = self.limits
  if worker_limits.max_plan_rows() > device.max_rows() ||
    worker_limits.max_prefill_rows() > device.max_rows() ||
    worker_limits.max_decode_rows() > device.max_rows() ||
    worker_limits.max_plan_tokens() > device.max_tokens() ||
    worker_limits.max_plan_pages() > device.max_pages() ||
    worker_limits.max_sequence_tokens() > device.max_sequence_tokens() ||
    worker_limits.max_token_id() > device.max_token_id() ||
    inference_limits.max_context_tokens() > device.max_sequence_tokens() ||
    inference_limits.max_context_tokens() > worker_limits.max_sequence_tokens() ||
    inference_limits.max_token_id() > device.max_token_id() ||
    inference_limits.max_token_id() > worker_limits.max_token_id() {
    raise InvalidBootstrap(RuntimeEnvelope)
  }
  @worker_wire.WorkerStartupContract::new(
    identity=self.identity,
    bootstrap_digest=self.digest,
    bootstrap_source_digest~,
    device_ordinal=self.device_ordinal,
    model_generation_value=model_generation.value(),
    worker_limits~,
    inference_limits~,
    has_predecessor~,
    predecessor_value~,
    streaming?,
    streaming_epoch~,
  ) catch {
    error => raise BootstrapWire(error)
  }
}
