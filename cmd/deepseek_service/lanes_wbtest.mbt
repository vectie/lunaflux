///|
test "shared compressed prefixes never touch side rings, even at the last valid row" {
  for width in 1..<=MAX_LANES {
    let size = shared_tokens(width)
    assert_true(size >= OUTPUT_LIMIT)
    assert_eq(size % CHUNK, 0)
    assert_true(
      size * width * 1024 + SIDE_BYTES * (width - 1) <= CAPACITY * 1024,
    )
    for lane in 0..<width {
      for op in [CHUNK, 0x10000 | 6, 0x20000] {
        let word = lane_word(op, lane)
        assert_eq(word & 0x3ffff, op)
        assert_eq(read_lane(word, width), lane)
      }
    }
    assert_true(
      (Some(read_lane(lane_word(1, width), width)) catch { _ => None }) is None,
    )
  }
  assert_eq(shared_tokens(1), CAPACITY)
  assert_eq(shared_tokens(8), 25088)
}

///|
test "overnight prefixes renew on extension and expire exactly one day later" {
  let book = @lease.Book::new(3, PREFIX_TTL_MS, weight=rows => rows)
  let ids = [1, 2, 3, 4]
  let (_, id) = book.publish(ids, 2, [], 0UL, scope=Some("owner"))
  let (parent, _, _) = book.longest("owner", ids, [], 43200000UL).unwrap()
  assert_eq(book.reserve(3, replacing=id).unwrap(), [])
  ignore(book.advance(parent, ids, 3, [], 43200000UL).unwrap())
  assert_true(book.longest("owner", ids, [], 129599999UL) is Some((_, _, 3)))
  assert_true(book.longest("owner", ids, [], 129600000UL) is None)
  assert_eq(book.expire(129600000UL), [id])
}

///|
test "dedicated reuse is opt in and relay namespaces take precedence" {
  assert_eq(prefix_scope(None, false), None)
  assert_eq(prefix_scope(None, true), Some("dedicated"))
  assert_eq(prefix_scope(Some(""), true), None)
  assert_eq(prefix_scope(Some("dedicated"), true), Some("relay/dedicated"))
  assert_eq(
    last_user_rows([
      0, 128803, 7, 128804, 128822, 1, 128803, 8, 9, 128804, 128822, 2,
    ]),
    2,
  )
}
