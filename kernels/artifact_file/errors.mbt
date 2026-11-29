///|
/// A path-bearing file is represented only by its manifest position.
#derive(Debug, Eq)
pub(all) enum ArtifactFileRef {
  ManifestFile
  ModuleFile(Int32)
}

///|
/// Lexical path-policy failures. The rejected path is never retained.
#derive(Debug, Eq)
pub(all) enum ArtifactPathIssue {
  EmptyPath
  PathTooLong
  AbsolutePath
  TraversalSegment
  InvalidPathCharacter
  DuplicatePath
}

///|
#derive(Debug, Eq)
pub(all) enum ManifestArea {
  ManifestRoot
  ManifestModelIdentity
  ManifestDeviceTarget
  ManifestModule
  ManifestEntryPoint
}

///|
#derive(Debug, Eq)
pub(all) enum ManifestField {
  SchemaVersionField
  ModelIdentityField
  ContentSha256Field
  PlanSha256Field
  DeviceTargetField
  ComputeMajorField
  ComputeMinorField
  SupportsBf16Field
  SupportsCublasLtField
  CatalogVersionField
  ModulesField
  ModuleSha256Field
  ModulePathField
  EntryPointsField
  FamilyIdField
  EntryPointIdField
  FunctionSymbolField
}

///|
#derive(Debug, Eq)
pub(all) enum ManifestValueIssue {
  ExpectedObject
  ExpectedArray
  ExpectedString
  ExpectedInteger
  ExpectedBoolean
  UnsupportedValue
  InvalidSha256
  CountExceeded
  StringTooLong
}

///|
#derive(Debug, Eq)
pub(all) enum ManifestIdentityPart {
  ModelContentIdentity
  ModelPlanIdentity
  DeviceComputeMajor
  DeviceComputeMinor
  DeviceBf16Support
  DeviceCublasLtSupport
  KernelCatalogVersion
}

///|
#derive(Debug, Eq)
pub(all) enum ArtifactFileLimit {
  ManifestBytes
  JsonDepth
  PathBytes
}

///|
/// Bounded collection within one inert module-file source declaration.
#derive(Debug, Eq)
pub(all) enum ArtifactFileSourceCount {
  SourceModules
  SourceEntryPoints
}

///|
/// Filesystem operation whose platform detail is deliberately suppressed.
#derive(Debug, Eq)
pub(all) enum ArtifactFileOperation {
  OpenFile
  StatFile
  SnapshotFile
  CloseFile
}

///|
/// Stable filesystem failure class. No descriptor, path, errno, or platform
/// message crosses the artifact-file boundary.
#derive(Debug, Eq)
pub(all) enum ArtifactFileIoIssue {
  AuthorityClosed
  Busy
  Failed
}

///|
/// Bounded, payload-safe failures from AOT manifest and module-file admission.
///
/// No variant retains a filesystem path, file contents, function symbol,
/// environment value, or raw I/O error.
#derive(Debug, Eq)
pub(all) suberror KernelArtifactFileError {
  InvalidExpectedManifestDigest
  InvalidLimit(ArtifactFileLimit)
  SourceCountExceeded(source~ : ArtifactFileSourceCount, maximum~ : Int32)
  InvalidPath(file~ : ArtifactFileRef, issue~ : ArtifactPathIssue)
  FileUnavailable(ArtifactFileRef)
  UnsupportedPathType(ArtifactFileRef)
  FileIo(
    file~ : ArtifactFileRef,
    operation~ : ArtifactFileOperation,
    issue~ : ArtifactFileIoIssue,
  )
  FileTooLarge(file~ : ArtifactFileRef, maximum~ : Int64)
  TotalModuleBytesExceeded(maximum~ : Int64)
  FileTruncated(ArtifactFileRef)
  FileChangedDuringRead(ArtifactFileRef)
  DigestMismatch(ArtifactFileRef)
  InvalidUtf8
  MalformedJson
  JsonDepthExceeded(maximum~ : Int32)
  DuplicateField(depth~ : Int32, index~ : Int32)
  UnknownField(area~ : ManifestArea, index~ : Int32)
  MissingField(area~ : ManifestArea, field~ : ManifestField)
  InvalidField(
    area~ : ManifestArea,
    field~ : ManifestField,
    issue~ : ManifestValueIssue,
    index~ : Int32,
  )
  IdentityMismatch(ManifestIdentityPart)
  ArtifactRejected(@artifact.KernelArtifactError)
}
