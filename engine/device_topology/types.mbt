///|
const MIN_LOCAL_RANKS : Int32 = 2

///|
const MAX_LOCAL_RANKS : Int32 = 16

///|
const MAX_DEVICE_NAME_UNITS : Int32 = 256

///|
/// One explicit rank identity. Array position is the stable rank; the ordinal
/// remains the process-visible device identity selected by deployment.
#derive(Debug, Eq)
pub struct LocalTopologyRank {
  priv ordinal : Int32
  priv name : String
  priv total_memory_bytes : Int64
  priv target : @catalog.DeviceTarget
}

///|
/// One canonical undirected link required by the initial local full mesh.
#derive(Debug, Eq)
pub struct LocalTopologyLink {
  priv lower_rank : Int32
  priv upper_rank : Int32
}

///|
/// Explicit initial Phase-7 same-host topology declaration.
#derive(Debug, Eq)
pub struct LocalTopologyDeclaration {
  priv ranks : ReadOnlyArray[LocalTopologyRank]
  priv links : ReadOnlyArray[LocalTopologyLink]
}

///|
/// One directed peer-access observation between process-visible ordinals.
#derive(Debug, Eq)
pub struct LocalPeerAccess {
  priv source_ordinal : Int32
  priv destination_ordinal : Int32
}

///|
/// One bounded authority-free device observation for host-testable projection.
#derive(Debug, Eq)
pub struct LocalProbeDevice {
  priv ordinal : Int32
  priv name : String
  priv total_memory_bytes : Int64
  priv target : @catalog.DeviceTarget
}

///|
/// Authority-free projection of a host device probe plus directed peer access.
#derive(Debug, Eq)
pub struct LocalTopologyProbeProjection {
  priv driver_version : Int32
  priv devices : ReadOnlyArray[LocalProbeDevice]
  priv peer_access : ReadOnlyArray[LocalPeerAccess]
}

///|
/// Immutable startup capability. It owns no context, communicator, or worker.
#derive(Debug, Eq)
pub struct AdmittedLocalTopology {
  priv driver_version : Int32
  priv ranks : ReadOnlyArray[LocalTopologyRank]
  priv target : @catalog.DeviceTarget
  priv link_count : Int32
}
