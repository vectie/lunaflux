///|
const MIN_TENSOR_PARALLEL_RANKS : Int32 = 2

///|
const MAX_TENSOR_PARALLEL_RANKS : Int32 = 16

///|
const MIN_RANK_MEMORY_CEILING_BYTES : Int64 = 268435456L

///|
const MAX_RANK_MEMORY_CEILING_BYTES : Int64 = 1125899906842624L

///|
const MAX_INT64 : Int64 = 0x7fffffffffffffffL

///|
/// Explicit rank identity and memory claim. It owns no device or allocation.
#derive(Debug, Eq)
pub struct TensorParallelRankDeclaration {
  priv rank : Int32
  priv world_size : Int32
  priv process_ordinal : Int32
  priv device_name : String
  priv target : @catalog.DeviceTarget
  priv peer_rank_count : Int32
  priv memory_ceiling_bytes : Int64
  priv weight_reserved_bytes : Int64
  priv activation_workspace_reserved_bytes : Int64
  priv kv_reserved_bytes : Int64
  priv collective_reserved_bytes : Int64
  priv reserved_total_bytes : Int64
}

///|
/// Explicit deployment declaration. Unsupported host and pipeline counts are
/// representable so startup admission can reject them deterministically.
#derive(Debug, Eq)
pub struct TensorParallelRuntimeDeclaration {
  priv host_count : Int32
  priv pipeline_stage_count : Int32
  priv ranks : ReadOnlyArray[TensorParallelRankDeclaration]
}

///|
/// Exact admitted capacity and identity for one stable rank.
#derive(Debug, Eq)
pub struct TensorParallelRankCapacity {
  priv rank : Int32
  priv world_size : Int32
  priv process_ordinal : Int32
  priv device_name : String
  priv target : @catalog.DeviceTarget
  priv peer_rank_count : Int32
  priv physical_bytes : Int64
  priv memory_ceiling_bytes : Int64
  priv weight_reserved_bytes : Int64
  priv activation_workspace_reserved_bytes : Int64
  priv kv_reserved_bytes : Int64
  priv collective_reserved_bytes : Int64
  priv reserved_total_bytes : Int64
  priv available_bytes : Int64
}

///|
/// Checked aggregate of the exact admitted per-rank capacities.
#derive(Debug, Eq)
pub struct TensorParallelAggregateCapacity {
  priv physical_bytes : Int64
  priv memory_ceiling_bytes : Int64
  priv weight_reserved_bytes : Int64
  priv activation_workspace_reserved_bytes : Int64
  priv kv_reserved_bytes : Int64
  priv collective_reserved_bytes : Int64
  priv reserved_total_bytes : Int64
  priv available_bytes : Int64
  priv minimum_rank_available_bytes : Int64
}

///|
/// Root-free, owner-free local tensor-parallel startup foundation.
#derive(Debug, Eq)
pub struct TensorParallelRuntimeAdmission {
  priv driver_version : Int32
  priv world_size : Int32
  priv target : @catalog.DeviceTarget
  priv peer_link_count : Int32
  priv ranks : ReadOnlyArray[TensorParallelRankCapacity]
  priv aggregate : TensorParallelAggregateCapacity
}

///|
priv struct TopologyRankFacts {
  rank : Int32
  process_ordinal : Int32
  device_name : String
  physical_bytes : Int64
  target : @catalog.DeviceTarget
}

///|
priv struct TopologyFacts {
  driver_version : Int32
  world_size : Int32
  target : @catalog.DeviceTarget
  peer_link_count : Int32
  ranks : ReadOnlyArray[TopologyRankFacts]
}
