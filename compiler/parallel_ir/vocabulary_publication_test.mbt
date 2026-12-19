///|
test "full logits preserve uneven token domains with equal collective slots" {
  let shards = [0, 1, 2].map(rank => {
    @parallel_ir.VocabularyShard::new(
      vocabulary=17,
      rank~,
      world=3,
      maximum_outputs=2,
      publication=FullLogits,
    )
  })
  assert_eq(shards.map(s => s.columns()), [(0, 5), (5, 6), (11, 6)])
  assert_eq(shards.map(s => s.transfer_width()), [12, 12, 12])
  assert_eq(shards[0].dense_logits_bytes(), 136L)
  assert_eq(shards[0].publication(), FullLogits)
  let non_emitting = shards[0].for_prefill_chunk(false)
  assert_eq(non_emitting.publication(), Elided)
  assert_eq(non_emitting.transfer_width(), 0)
  assert_eq(non_emitting.dense_logits_bytes(), 0L)
  let emitting = shards[0].for_prefill_chunk(true)
  assert_eq(emitting.publication(), FullLogits)
  assert_eq(emitting.transfer_width(), 12)
  try
    @parallel_ir.VocabularyShard::new(
      vocabulary=16777216,
      rank=0,
      world=2,
      maximum_outputs=1024,
      publication=FullLogits,
    )
  catch {
    _ => ()
  } noraise {
    _ => fail("expected publication budget failure")
  }
}
