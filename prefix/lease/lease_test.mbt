///|
test "reuse needs an exact private prefix, final replay row and valid lifetime" {
  let book = @lease.Book::new(1, 100UL)
  let ids = [1, 2, 3, 4]
  let (ticket, id) = book.publish(ids, 3, [(1, b"pic")], 1UL)
  assert_eq(book.lookup(ticket, [1, 2, 3, 8], [(1, b"pic")], 5UL), (id, 3))
  assert_eq(book.lookup(ticket, ids, [(1, b"other")], 5UL), (0, 0))
  assert_eq(book.lookup(ticket, [1, 3, 2, 4], [(1, b"pic")], 5UL), (0, 0))
  assert_eq(book.lookup(ticket, [1, 2, 3], [(1, b"pic")], 5UL), (0, 0))
  assert_eq(book.lookup("unknown", ids, [(1, b"pic")], 5UL), (0, 0))
  assert_eq(book.lookup(ticket, ids, [(1, b"pic")], 101UL), (0, 0))
  assert_eq(book.expire(102UL), [id])
}

///|
test "displace least recently used only when space required" {
  let b = @lease.Book::new(2, 100UL)
  let (a, _) = b.publish([1, 2], 1, [], 1UL)
  let (_, old) = b.publish([2, 3], 1, [], 2UL)
  ignore(b.lookup(a, [1, 4], [], 3UL))
  assert_eq(b.expire(4UL), [])
  assert_eq(b.expire(4UL, reserve=true), [old])
}

///|
test "advancing a full book rotates one lease and binds the new rows and images" {
  let b = @lease.Book::new(2, 100UL)
  let ids = [1, 2, 3, 4, 5]
  let (old, id) = b.publish(ids, 2, [], 1UL)
  let (other, second) = b.publish(ids, 3, [], 2UL)
  assert_true(b.advance(old, [9, 2, 3, 4], 3, [], 3UL) is None)
  assert_true(b.advance(old, ids, 2, [], 3UL) is None)
  assert_true(b.advance(old, ids, 5, [], 3UL) is None)
  let (key, same) = b.advance(old, ids, 4, [(3, b"pic")], 4UL).unwrap()
  assert_eq(id, same)
  assert_false(key == old)
  assert_eq(b.lookup(old, ids, [], 5UL), (0, 0))
  assert_eq(b.lookup(other, ids, [], 5UL), (second, 3))
  assert_eq(b.lookup(key, ids, [], 5UL), (0, 0))
  assert_eq(b.lookup(key, [1, 2, 0, 4, 5], [(3, b"pic")], 5UL), (0, 0))
  assert_eq(b.lookup(key, ids, [(3, b"pic")], 5UL), (id, 4))
  assert_true(b.advance(other, ids, 4, [], 102UL) is None)
  assert_eq(b.expire(102UL), [second])
  assert_eq(b.expire(104UL), [id])
}

///|
test "automatic matching keeps separate owners and image histories private" {
  let book = @lease.Book::new(9, 100UL)
  for i in 0..<9 {
    let (internal, _) = book.publish(
      [i, 2, 3],
      2,
      [(1, b"image")],
      1UL,
      scope=Some("owner"),
    )
    assert_eq(book.lookup(internal, [i, 2, 3], [(1, b"image")], 2UL), (0, 0))
  }
  for i in 0..<9 {
    let ids = [i, 2, 3, 4]
    assert_true(book.longest("other", ids, [(1, b"image")], 3UL) is None)
    assert_true(book.longest("owner", ids, [(1, b"changed")], 3UL) is None)
    let (key, _, rows) = book
      .longest("owner", ids, [(1, b"image")], 3UL)
      .unwrap()
    assert_eq(rows, 2)
    ignore(book.advance(key, ids, 3, [(1, b"image")], 4UL).unwrap())
    assert_true(
      book.longest("owner", ids, [(1, b"image")], 5UL) is Some((_, _, 3)),
    )
    assert_true(book.longest("owner", ids, [(1, b"image")], 104UL) is None)
  }
}

///|
test "weighted reservations preserve the longest match and reject oversized snapshots" {
  let book = @lease.Book::new(5, 100UL, weight=rows => rows)
  let ids = [1, 2, 3, 4, 5, 6]
  let (_, old) = book.publish(ids, 2, [], 1UL, scope=Some("a"))
  let (_, latest) = book.publish(ids, 3, [], 2UL, scope=Some("a"))
  assert_true(book.reserve(6) is None)
  assert_true(book.longest("a", ids, [], 3UL) is Some((_, _, 3)))
  assert_true(book.longest("a", [1, 2, 9, 4], [], 4UL) is Some((_, _, 2)))
  assert_eq(book.reserve(5, replacing=latest).unwrap(), [old])
}

///|
test "restart preserves prefix identity, expiry and serial high water mark" {
  let old = @lease.Book::new(2, 500UL)
  let ids = [1, 2, 3, 4, 5]
  let (_, direct) = old.publish(ids, 4, [], 1UL)
  let (_, id) = old.publish(ids, 4, [(1, b"pic")], 2UL, scope=Some("owner"))
  let data = old.grant(id)
  assert_true(old.grant(direct).is_empty())
  let fresh = @lease.Book::new(2, 500UL)
  assert_false(fresh.recover(id, b"partial", 10, 2, 5UL))
  assert_false(fresh.recover(id + 1, data, 10, 2, 5UL))
  assert_false(fresh.recover(id, data, 10, 3, 5UL))
  assert_false(fresh.recover(id, data, 10, 2, 502UL))
  assert_true(fresh.recover(id, data, 10, 2, 5UL))
  assert_false(fresh.recover(id, data, 10, 2, 6UL))
  assert_true(fresh.longest("other", ids, [(1, b"pic")], 7UL) is None)
  assert_true(fresh.longest("owner", ids, [], 7UL) is None)
  assert_true(
    fresh.longest("owner", ids, [(1, b"pic")], 7UL) is Some((_, 2, 4)),
  )
  let (_, next) = fresh.publish(ids, 2, [], 10UL, scope=Some("other"))
  assert_eq(next, 3)
  assert_eq(fresh.expire(502UL), [2])
}

///|
test "a recovered catalog cannot exceed the new capacity" {
  let old = @lease.Book::new(2, 500UL)
  let (_, id) = old.publish([1, 2, 3], 2, [], 1UL, scope=Some("x"))
  let fresh = @lease.Book::new(1, 500UL, weight=rows => rows)
  assert_false(fresh.recover(id, old.grant(id), 10, 2, 5UL))
}
