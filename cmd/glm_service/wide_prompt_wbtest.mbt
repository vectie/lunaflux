///|
test "MTP control frames partition the previous target, including a full tail" {
  for n in 1..<=256 {
    let (stripe, tail) = ingest_tail(n)
    assert_true(tail > 0 && tail <= 32)
    assert_eq(32 * stripe + tail, n)
    let graph = ingest_queue(stripe)
    assert_true(graph == 0 || graph >= 4)
    assert_true(graph < 4 + (n - 1) / 32)
  }
  assert_eq(ingest_tail(94), (2, 30))
  assert_eq(ingest_tail(96), (2, 32))
  assert_eq(ingest_tail(97), (3, 1))
}

///|
test "a fresh productive chain needs no forced shallow probe" {
  let hit = MtpDepth::new()
  let miss = MtpDepth::new()
  for _ in 0..<6 {
    hit.record(2, 2, 100UL)
    miss.record(2, 0, 100UL)
  }
  assert_eq(hit.pooled_choice(2), 2)
  assert_eq(hit.pooled_choice(1), 1)
  assert_eq(miss.pooled_choice(2), 1)
  assert_eq(miss.reached, 0)
  hit.record(1, 1, 50UL)
  assert_eq(hit.pooled_choice(2), 1)
}
