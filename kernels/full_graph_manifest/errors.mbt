///|
/// Payload-safe validation classes for offline full-graph manifest production.
#derive(Debug, Eq)
pub(all) enum FullGraphManifestRule {
  Limits
  ContractScope
  CatalogVersion
  ModelIdentity
  DeviceTarget
  Profile
  OperationCoverage
  OperationOrder
  EntryPoint
  LaunchDimensions
  OperandContract
  WorkspaceContract
  ModulePath
  FunctionSymbol
  ModuleOrdering
  ManifestBytes
}

///|
/// Offline production failures never retain a path, symbol, model payload, or
/// generated document fragment.
#derive(Debug, Eq)
pub(all) suberror FullGraphManifestError {
  Invalid(FullGraphManifestRule)
  Mismatch(rule~ : FullGraphManifestRule, operation_index~ : Int32)
  LimitExceeded(rule~ : FullGraphManifestRule, maximum~ : Int64)
}
