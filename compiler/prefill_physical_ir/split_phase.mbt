///|
/// Distinct execution phase descriptors derived from one ExecutionEnvelope.
/// Separates time-multiplexed workspace sizing from persistent KV capacity so
/// wide prefill (e.g. 128 rows) and lean decode (1..8 rows) share one arena.
pub struct SplitPhasePlan {
  priv envelope : ExecutionEnvelope
  priv prefill_workspace_bytes : Int64
  priv decode_workspace_bytes : Int64
  priv split_rank_prompt_reduce : Bool
}

///|
pub fn SplitPhasePlan::new(
  envelope : ExecutionEnvelope,
  bytes_per_prefill_row~ : Int64,
  bytes_per_decode_row~ : Int64,
  split_rank_prompt_reduce~ : Bool = true,
) -> SplitPhasePlan raise PrefillPlanError {
  guard bytes_per_prefill_row > 0L && bytes_per_decode_row > 0L else {
    raise InvalidGeometry
  }
  let prefill_workspace_bytes = envelope.prefill_chunk_rows().to_int64() *
    bytes_per_prefill_row
  let decode_workspace_bytes = envelope.decode_max_rows().to_int64() *
    bytes_per_decode_row
  {
    envelope,
    prefill_workspace_bytes,
    decode_workspace_bytes,
    split_rank_prompt_reduce,
  }
}

///|
/// Shared, time-multiplexed activation workspace size: `max(prefill, decode)`
/// rather than the sum of both phases.
pub fn SplitPhasePlan::shared_arena_bytes(self : Self) -> Int64 {
  Int64::max(self.prefill_workspace_bytes, self.decode_workspace_bytes)
}

///|
pub fn SplitPhasePlan::elides_intermediate_vocab(self : Self) -> Bool {
  self.envelope.prefill_chunk_rows() > 0
}

///|
pub fn SplitPhasePlan::split_rank_prompt_reduce(self : Self) -> Bool {
  self.split_rank_prompt_reduce
}

///|
pub fn SplitPhasePlan::terminal_prefill_outputs(_self : Self) -> Int32 {
  1
}

///|
pub fn SplitPhasePlan::decode_outputs(self : Self) -> Int32 {
  self.envelope.decode_max_rows()
}
