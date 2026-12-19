///|
/// Immutable deployment plan for DeepSeek-V4.1-Flash-1214 external Engram
/// token-hash lookup tables (layers 1 & 14, ~101.5 GiB raw per shard).
/// Keeps Engram tables in zero-copy host-pinned / mmap per-rank packed shards
/// (`engram-token-map.bin`) so they never consume GB10 GPU weight/KV headroom.
pub struct ExternalEngramPlan {
  priv layers : ReadOnlyArray[Int32]
  priv rank : Int32
  priv world_size : Int32
  priv token_map_file : String
  priv shard_bytes_per_rank : Int64
  priv zero_copy_mmap : Bool
}

///|
pub fn ExternalEngramPlan::deepseek_v41_flash_1214(
  rank~ : Int32,
  world_size~ : Int32 = 2,
  shard_bytes_per_rank~ : Int64,
  token_map_file~ : String = "engram-token-map.bin",
  zero_copy_mmap~ : Bool = true,
) -> ExternalEngramPlan {
  {
    layers: ReadOnlyArray::from_array([1, 14]),
    rank,
    world_size,
    token_map_file,
    shard_bytes_per_rank,
    zero_copy_mmap,
  }
}

///|
pub fn ExternalEngramPlan::layers(self : Self) -> ReadOnlyArray[Int32] {
  self.layers
}

///|
pub fn ExternalEngramPlan::rank(self : Self) -> Int32 {
  self.rank
}

///|
pub fn ExternalEngramPlan::world_size(self : Self) -> Int32 {
  self.world_size
}

///|
pub fn ExternalEngramPlan::token_map_file(self : Self) -> String {
  self.token_map_file
}

///|
pub fn ExternalEngramPlan::shard_bytes_per_rank(self : Self) -> Int64 {
  self.shard_bytes_per_rank
}

///|
/// Zero-copy mmap Engram shards reside in page-aligned host/unified memory
/// and contribute 0 bytes to the GPU KV/weight allocation budget.
pub fn ExternalEngramPlan::gpu_budget_bytes(self : Self) -> Int64 {
  if self.zero_copy_mmap {
    0L
  } else {
    self.shard_bytes_per_rank
  }
}
