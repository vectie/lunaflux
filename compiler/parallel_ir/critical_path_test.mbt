///|
test "compute overlap and earlier rank waits are not charged twice" {
  assert_eq(
    @parallel_ir.joined_cost([[7.0, 5.0], [3.0, 8.0]], service=1.0),
    9.0,
  )
  assert_eq(@parallel_ir.joined_cost([[9.0], [9.0]], service=0.0), 9.0)
  try @parallel_ir.joined_cost([[1.0], []], service=0.0) catch {
    _ => ()
  } noraise {
    _ => fail("missing peer")
  }
}
