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
