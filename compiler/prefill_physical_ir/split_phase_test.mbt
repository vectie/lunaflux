///|
test "split phase plan time-multiplexes 128-row prefill and 8-row decode in one arena" {
  let env = @prefill_physical_ir.ExecutionEnvelope::new(
    decode_max_rows=8,
    prefill_chunk_rows=128,
    context_capacity=262144,
    max_active_requests=4,
  )
  let split = @prefill_physical_ir.SplitPhasePlan::new(
    env,
    bytes_per_prefill_row=65536L,
    bytes_per_decode_row=65536L,
  )
  assert_eq(split.shared_arena_bytes(), 128L * 65536L)
  assert_true(split.elides_intermediate_vocab())
  assert_true(split.split_rank_prompt_reduce())
  assert_eq(split.terminal_prefill_outputs(), 1)
  assert_eq(split.decode_outputs(), 8)
}
