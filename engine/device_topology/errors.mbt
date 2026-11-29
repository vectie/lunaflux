///|
/// Bounded topology validation area. No device name or vendor payload enters
/// an error.
#derive(Debug, Eq)
pub(all) enum LocalTopologyArea {
  DeclarationRanks
  DeclarationLinks
  ProbeDevices
  ProbeLinks
  AdmissionRanks
  AdmissionLinks
}

///|
/// Stable fail-closed topology rule.
#derive(Debug, Eq)
pub(all) enum LocalTopologyRule {
  TooFew
  TooMany
  InvalidOrdinal
  InvalidName
  InvalidMemory
  RankOrder
  Duplicate
  Incomplete
  Unsupported
  HeterogeneousTarget
  ProbeUnavailable
  CountMismatch
  IdentityMismatch
  TargetMismatch
}

///|
/// Payload-safe startup rejection with bounded rank/link indexes only.
#derive(Debug, Eq)
pub(all) suberror LocalTopologyError {
  InvalidLocalTopology(
    area~ : LocalTopologyArea,
    rule~ : LocalTopologyRule,
    first~ : Int32,
    second~ : Int32,
  )
}

///|
fn invalid(
  area : LocalTopologyArea,
  rule : LocalTopologyRule,
  first : Int32,
  second : Int32,
) -> LocalTopologyError {
  InvalidLocalTopology(area~, rule~, first~, second~)
}
