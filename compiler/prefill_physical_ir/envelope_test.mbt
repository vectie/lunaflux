///|
test "execution envelope decouples prefill from decode and derives unique queues" {
  let env = @prefill_physical_ir.ExecutionEnvelope::new(
    decode_max_rows=3,
    prefill_chunk_rows=128,
    context_capacity=262144,
    max_active_requests=4,
  )
  assert_eq(env.decode_max_rows(), 3)
  assert_eq(env.prefill_chunk_rows(), 128)
  assert_eq(env.draft_ingest_capacity(), 128)
  assert_eq(env.max_physical_rows(), 128)
  assert_eq(env.collective_widths(), [1, 2, 3, 128])
  // A 94-token prompt fits in a single prefill pass at chunk=128.
  let plan = env.prefill_plan(input_tokens=94)
  assert_eq(plan.chunk_count(), 1)
  assert_eq(plan.range(0), (0, 94))
  assert_true(plan.produces_token(0))
  // A 200-token prompt splits cleanly into 128 + 72 with only chunk 1 emitting.
  let plan2 = env.prefill_plan(input_tokens=200)
  assert_eq(plan2.chunk_count(), 2)
  assert_eq(plan2.range(0), (0, 128))
  assert_false(plan2.produces_token(0))
  assert_eq(plan2.range(1), (128, 200))
  assert_true(plan2.produces_token(1))
}

///|
test "execution envelope rejects invalid geometry" {
  try
    @prefill_physical_ir.ExecutionEnvelope::new(
      decode_max_rows=0,
      prefill_chunk_rows=128,
      context_capacity=262144,
      max_active_requests=1,
    )
  catch {
    _ => ()
  } noraise {
    _ => fail("expected InvalidGeometry for decode_max_rows=0")
  }
  try
    @prefill_physical_ir.ExecutionEnvelope::new(
      decode_max_rows=3,
      prefill_chunk_rows=512,
      context_capacity=256,
      max_active_requests=1,
    )
  catch {
    _ => ()
  } noraise {
    _ => fail("expected InvalidGeometry when prefill exceeds context")
  }
}
