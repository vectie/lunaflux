///|
test "a long context cannot overlap any short lane, even when zero is free" {
  let pool = @sequence_slots.Slots::new(8, 4096)
  for i in 0..<8 {
    assert_eq(pool.acquire(4096), Some(i))
  }
  assert_eq(pool.acquire(1), None)
  pool.release(0)
  assert_eq(pool.acquire(4097), None)
  assert_eq(pool.acquire(3), Some(0))
  for i in 0..<8 {
    pool.release(i)
  }
  assert_eq(pool.acquire(4097), Some(0))
  assert_eq(pool.acquire(1), None)
  pool.release(0)
  assert_eq(pool.in_use(), 0)
  assert_eq(pool.acquire(1), Some(0))
}
