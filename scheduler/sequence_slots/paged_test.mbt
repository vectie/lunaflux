///|
test "paged admission keeps the main bank free for a long context" {
  let p = @sequence_slots.Slots::new(8, 540672)
  for i in 1..<8 {
    assert_eq(p.acquire(25088, compact=true), Some(i))
  }
  assert_eq(p.acquire(540672), Some(0))
  assert_eq(p.acquire(1), None)
  for i in 0..<8 {
    p.release(i)
  }
  for i in 0..<8 {
    assert_eq(p.acquire(540672), Some(i))
  }
  assert_eq(p.acquire(540672), None)
}
