///|
/// Version of the serialized catalog contract.
#derive(Debug, Eq)
pub struct CatalogVersion {
  priv value : Int32
}

///|
/// Semantic version of one operation implementation contract.
#derive(Debug, Eq)
pub struct KernelSemanticVersion {
  priv value : Int32
}

///|
/// SHA-256 identity of one AOT CUDA module. No artifact path is stored.
#derive(Debug, Eq, Hash)
pub struct AotArtifactDigest {
  priv value : String
}

///|
/// Stable identity of one callable kernel family inside an AOT module.
///
/// The integer is scoped by the module digest. It identifies an ABI family,
/// not a concrete launch shape or CUDA symbol.
#derive(Debug, Eq, Hash)
pub struct AotKernelFamilyId {
  priv value : Int32
}

///|
/// Content-addressed module plus one stable ABI family within that module.
#derive(Debug, Eq, Hash)
pub struct AotKernelFamily {
  priv module_digest : AotArtifactDigest
  priv family_id : AotKernelFamilyId
}

///|
/// Stable identity of one callable entry point within an AOT kernel family.
#derive(Debug, Eq, Hash)
pub struct AotKernelEntryPointId {
  priv value : Int32
}

///|
/// Fully qualified entry-point identity. CUDA symbol spelling is admitted
/// separately with the module bytes and is never used as this identity.
#derive(Debug, Eq, Hash)
pub struct AotKernelEntryPoint {
  priv family : AotKernelFamily
  priv entry_point_id : AotKernelEntryPointId
}

///|
/// Concrete production implementation selected at startup.
#derive(Debug, Eq)
pub(all) enum KernelImplementationId {
  VendorBf16GemmImplicitHeuristicV1
  ContentAddressedAot(AotKernelFamily)
}

///|
pub fn CatalogVersion::from_stable_int(
  value : Int32,
) -> CatalogVersion raise CatalogError {
  if value <= 0 {
    raise InvalidCatalog(NonPositiveVersion)
  }
  { value, }
}

///|
pub fn CatalogVersion::v1() -> CatalogVersion {
  { value: 1, }
}

///|
/// Catalog contract whose entries name the complete paged-KV semantic ABI.
pub fn CatalogVersion::v3() -> CatalogVersion {
  { value: 3, }
}

///|
/// Catalog contract whose entries bind the exact numeric operation ABI.
pub fn CatalogVersion::v4() -> CatalogVersion {
  { value: 4, }
}

///|
pub fn CatalogVersion::as_int(self : CatalogVersion) -> Int32 {
  self.value
}

///|
pub fn KernelSemanticVersion::from_stable_int(
  value : Int32,
) -> KernelSemanticVersion raise CatalogError {
  if value <= 0 {
    raise InvalidCatalog(NonPositiveVersion)
  }
  { value, }
}

///|
pub fn KernelSemanticVersion::v1() -> KernelSemanticVersion {
  { value: 1, }
}

///|
/// Paged-KV operation ABI with ordered live inputs and persistent state.
pub fn KernelSemanticVersion::v3() -> KernelSemanticVersion {
  { value: 3, }
}

///|
/// Paged-KV operation ABI bound to one exact numeric execution digest.
pub fn KernelSemanticVersion::v4() -> KernelSemanticVersion {
  { value: 4, }
}

///|
pub fn KernelSemanticVersion::as_int(self : KernelSemanticVersion) -> Int32 {
  self.value
}

///|
fn is_lower_sha256(value : String) -> Bool {
  if value.length() != 64 {
    return false
  }
  for character in value {
    if !(character is ('0'..<='9') || character is ('a'..<='f')) {
      return false
    }
  }
  true
}

///|
pub fn AotArtifactDigest::from_sha256(
  value : String,
) -> AotArtifactDigest raise CatalogError {
  if !is_lower_sha256(value) {
    raise InvalidCatalog(InvalidArtifactDigest)
  }
  { value, }
}

///|
pub fn AotArtifactDigest::sha256(self : AotArtifactDigest) -> String {
  self.value
}

///|
pub fn AotKernelFamilyId::from_stable_int(
  value : Int32,
) -> AotKernelFamilyId raise CatalogError {
  if value <= 0 {
    raise InvalidCatalog(InvalidAotFamilyId)
  }
  { value, }
}

///|
pub fn AotKernelFamilyId::as_int(self : AotKernelFamilyId) -> Int32 {
  self.value
}

///|
pub fn AotKernelFamily::new(
  module_digest~ : AotArtifactDigest,
  family_id~ : AotKernelFamilyId,
) -> AotKernelFamily {
  { module_digest, family_id, }
}

///|
pub fn AotKernelFamily::module_digest(
  self : AotKernelFamily,
) -> AotArtifactDigest {
  self.module_digest
}

///|
pub fn AotKernelFamily::family_id(self : AotKernelFamily) -> AotKernelFamilyId {
  self.family_id
}

///|
pub fn AotKernelEntryPointId::from_stable_int(
  value : Int32,
) -> AotKernelEntryPointId raise CatalogError {
  if value <= 0 {
    raise InvalidCatalog(InvalidAotEntryPointId)
  }
  { value, }
}

///|
pub fn AotKernelEntryPointId::as_int(self : AotKernelEntryPointId) -> Int32 {
  self.value
}

///|
pub fn AotKernelEntryPoint::new(
  family~ : AotKernelFamily,
  entry_point_id~ : AotKernelEntryPointId,
) -> AotKernelEntryPoint {
  { family, entry_point_id, }
}

///|
pub fn AotKernelEntryPoint::family(
  self : AotKernelEntryPoint,
) -> AotKernelFamily {
  self.family
}

///|
pub fn AotKernelEntryPoint::entry_point_id(
  self : AotKernelEntryPoint,
) -> AotKernelEntryPointId {
  self.entry_point_id
}
