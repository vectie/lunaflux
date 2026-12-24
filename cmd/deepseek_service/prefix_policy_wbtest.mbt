///|
test "the first real user caps shared scope and the rest remains private" {
  let ids = Array::make(2600, 11)
  let b = boundary_for(Some("key"), Some("org"), ids, 1028, 2500).unwrap()
  assert_eq(b.rows, 1024)
  assert_eq(b.scope, "template/org")
  let book = @lease.Book::new(20, 100UL)
  let (_, root) = book.publish(ids, b.rows, [], 1UL, scope=Some(b.scope))
  ignore(book.publish(ids, 2048, [], 2UL, scope=Some("key"), parent=root))
  assert_eq(best_match(book, "key", ids, [], Some(b), 3UL).unwrap().2, 2048)
  assert_eq(best_match(book, "other", ids, [], Some(b), 3UL).unwrap().2, 1024)
  assert_true(best_match(book, "key", ids, [], None, 3UL) is None)
  assert_eq(
    boundary_for(Some("key"), Some("org"), ids, 100, 2500).unwrap().scope,
    "key",
  )
  ids[0] = 3
  assert_true(best_match(book, "key", ids, [], Some(b), 3UL) is None)
}
