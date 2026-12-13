///|
test "lookahead belongs to the complete target-committed prefix" {
  let ahead = [17, 23]
  assert_eq(next_draft_after_commit(Some(11), 11, Some(17), ahead[:]), Some(23))
  assert_eq(next_draft_after_commit(Some(11), 12, Some(17), ahead[:]), None)
  assert_eq(next_draft_after_commit(Some(11), 11, Some(19), ahead[:]), None)
  assert_eq(next_draft_after_commit(None, 11, None, ahead[:]), None)
  assert_eq(next_draft_after_commit(Some(11), 11, Some(17), ahead[:1]), None)
}
