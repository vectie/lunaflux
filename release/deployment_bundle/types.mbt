///|
/// Exact supported Linux architecture of one staged deployment bundle.
#derive(Debug, Eq)
pub(all) enum DeploymentBundleArchitecture {
  X86_64
  Aarch64
}

///|
/// Independent lowercase SHA-256 of the canonical bundle-evidence bytes.
#derive(Debug, Eq, Hash)
pub struct DeploymentBundleDigest(String)

///|
/// Startup bounds for canonical bundle-evidence admission.
pub struct DeploymentBundleLimits {
  priv maximum_bytes : Int32
  priv maximum_base_image_bytes : Int32
  priv maximum_locator_bytes : Int32
}

///|
/// Root-free evidence for one exact, compiler/JIT-free staged deployment.
///
/// The record owns no filesystem, image, model, process, or reviewer
/// authority. The release host must still run the exact bundle and OCI
/// verifiers against the staged bytes.
pub struct DeploymentBundleEvidence {
  priv digest : DeploymentBundleDigest
  priv base_image : String
  priv architecture : DeploymentBundleArchitecture
  priv launch_file_sha256 : String
  priv runtime_descriptor_relative : String
  priv runtime_descriptor_sha256 : String
  priv instance_policy_relative : String
  priv instance_policy_sha256 : String
  priv lunaflux_executable_sha256 : String
  priv worker_executable_sha256 : String
  priv model_inventory_sha256 : String
  priv policy_inventory_sha256 : String
  priv kernel_manifest_relative : String
  priv kernel_manifest_sha256 : String
  priv kernel_inventory_sha256 : String
  priv runtime_library_inventory_sha256 : String
  priv rootfs_inventory_sha256 : String
  priv assembly_input_sha256 : String
  priv assembler_sha256 : String
  priv canonical : Bytes
}

///|
/// Stable payload-free bundle-evidence areas.
#derive(Debug, Eq)
pub(all) enum DeploymentBundleArea {
  Evidence
  BaseImage
  Architecture
  LaunchFile
  RuntimeDescriptor
  InstancePolicy
  Executable
  ModelInventory
  PolicyInventory
  KernelManifest
  KernelInventory
  RuntimeLibraryInventory
  RootfsInventory
  AssemblyInput
  Assembler
  Policy
}

///|
/// Stable payload-free bundle-evidence admission failures.
#derive(Debug, Eq)
pub(all) suberror DeploymentBundleError {
  InvalidLimit
  InvalidExpectedDigest
  EvidenceTooLarge
  InvalidUtf8
  NonCanonicalEvidence
  InvalidField(DeploymentBundleArea)
  DigestMismatch
  ReleaseEvidenceRejected
}

///|
pub extend DeploymentBundleArchitecture with @debug.Debug::{to_repr}

///|
pub extend DeploymentBundleArchitecture with Eq::{not_equal, equal}

///|
pub extend DeploymentBundleDigest with @debug.Debug::{to_repr}

///|
pub extend DeploymentBundleDigest with Eq::{not_equal, equal}

///|
pub extend DeploymentBundleDigest with Hash::{hash, hash_combine}

///|
pub extend DeploymentBundleArea with @debug.Debug::{to_repr}

///|
pub extend DeploymentBundleArea with Eq::{not_equal, equal}

///|
pub extend DeploymentBundleError with @debug.Debug::{to_repr}

///|
pub extend DeploymentBundleError with Eq::{not_equal, equal}
