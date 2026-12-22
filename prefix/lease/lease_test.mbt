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
