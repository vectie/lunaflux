///|
test "triple lookahead checks both accepted drafts, bonus and tail before reuse" {
  let full = [42, 43, 44]
  for emitted in [1, 2] {
    assert_true(
      next_triple_draft_after_commit(emitted, 42, 3, false, full[:]).is_empty(),
    )
  }
  for
    (bonus, left, stop, ahead) in [
      (0, 4, false, full),
      (42, 3, true, full),
      (42, 1, false, full),
      (42, 0, false, []),
      (42, 2, false, full),
      (42, 4, false, [42]),
      (42, 3, false, [42, 43, 151936]),
      (42, 3, false, [42, -1, 43]),
      (42, 4, false, []),
    ] {
    assert_true(
      next_triple_draft_after_commit(3, bonus, left, stop, ahead[:]).is_empty(),
    )
  }
  assert_eq(
    next_triple_draft_after_commit(3, 42, 2, false, [42, 9]).to_owned(),
    [9],
  )
  assert_eq(
    next_triple_draft_after_commit(3, 42, 4, false, full[:]).to_owned(),
    [43, 44],
  )
}
