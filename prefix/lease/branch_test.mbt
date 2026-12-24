///|
test "branches charge one root, revoke with it, and survive verified restart" {
  let book = @lease.Book::new(9, 100UL, weight=r => r + 1)
  let ids = [1, 2, 3, 4, 5, 6, 7]
  let (_, root) = book.publish(ids, 4, [], 1UL, scope=Some("public"))
  let (_, leaf) = book.publish(ids, 5, [], 2UL, scope=Some("key"), parent=root)
  assert_eq(book.parent(leaf), (root, 4))
  assert_false(book.can_branch(leaf, 6))
  assert_true(book.longest("key", ids, [], 3UL) is None)
  assert_true(
    book.longest("key", ids, [], 3UL, allowed=Some("public")) is Some((_, _, 5)),
  )
  assert_true(
    book.longest("sibling", ids, [], 3UL, allowed=Some("public")) is None,
  )
  assert_eq(book.reserve(6, parent=root).unwrap(), [leaf])
  assert_false(book.reserve(12, parent=root) is Some(_))
  let (_, child) = book.publish(ids, 6, [], 4UL, scope=Some("key"), parent=root)
  let restart = @lease.Book::new(9, 100UL, weight=r => r + 1)
  assert_false(
    restart.recover(child, book.grant(child), 8, 2, 5UL, indexed=true),
  )
  assert_true(restart.recover(root, book.grant(root), 8, 2, 5UL, indexed=true))
  assert_true(
    restart.recover(child, book.grant(child), 8, 2, 5UL, indexed=true),
  )
  assert_true(
    restart.longest("key", ids, [], 6UL, allowed=Some("public")) is None,
  )
  assert_true(
    restart.longest("key", ids, [], 6UL, allowed=Some("public"), indexed=true)
    is Some((_, _, 6)),
  )
  restart.confirm(root)
  restart.confirm(child)
  assert_true(
    restart.longest("key", ids, [], 7UL, allowed=Some("public"))
    is Some((_, _, 6)),
  )
  assert_eq(restart.invalidate(root), [root, child])
  assert_true(
    restart.longest("key", ids, [], 7UL, allowed=Some("public")) is None,
  )
  assert_eq(book.expire(101UL).length(), 2)
}

///|
test "all budgets admit eight private branches on a single aligned 30K root" {
  let ids = Array::make(31395, 1)
  for gib in [32, 64, 128] {
    let book = @lease.Book::new(gib * 1024, 1000UL, weight=rows => {
      47 + (rows * 3200 + 1048575) / 1048576
    })
    let (_, root) = book.publish(ids, 30720, [], 1UL, scope=Some("org"))
    for i in 0..<8 {
      ids[30721] = i
      assert_eq(book.reserve(31232, parent=root).unwrap(), [])
      ignore(book.publish(ids, 31232, [], 2UL, scope=Some("leaf"), parent=root))
    }
    assert_true(
      book.metrics(0UL) is { "cache_retained_mib": Number(533.0, ..), .. },
    )
    assert_true(book.reserve(30720, parent=root) is None)
  }
}

///|
test "cross-key coalescing requires a common trusted domain and identical leading ids" {
  let a = [1, 2, 3, 4]
  assert_eq(@lease.reference("p", a, 3), @lease.reference("p", [1, 2, 3, 8], 3))
  assert_true(
    @lease.reference("p", a, 3) != @lease.reference("p", [2, 2, 3, 4], 3),
  )
  assert_true(@lease.reference("p", a, 3) != @lease.reference("q", a, 3))
}
