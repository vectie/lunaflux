///|
test "shared compressed prefixes never touch side rings, even at the last valid row" {
  for width in 1..<=MAX_LANES {
    let size = shared_tokens(width)
    assert_true(size >= DEFAULT_OUTPUT + CHUNK)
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
  assert_eq(shared_tokens(8), 39424)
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

///|
test "changed user input can reuse the shared block without reusing a private suffix" {
  let ids = Array::make(CHUNK * 5 + 4, 11)
  ids[2 * CHUNK + 11] = 128803
  ids[ids.length() - 2] = 128804
  let last = 5 * CHUNK
  let common = shared_boundary(2 * CHUNK + 11, last)
  assert_eq(common, 2 * CHUNK)
  assert_eq(shared_boundary(2 * CHUNK + 11, common), 0)
  let b = @lease.Book::new(10000, PREFIX_TTL_MS, weight=x => x)
  ignore(b.publish(ids, common, [], 1UL, scope=Some("team")))
  ignore(b.publish(ids, last, [], 2UL, scope=Some("team")))
  assert_eq(b.longest("team", ids, [], 3UL).unwrap().2, last)
  ids[2 * CHUNK + 12] = 33
  assert_eq(b.longest("team", ids, [], 4UL).unwrap().2, common)
  assert_true(b.longest("other", ids, [], 4UL) is None)
  ids[1] = 42
  assert_true(b.longest("team", ids, [], 4UL) is None)
}

///|
test "tool results fork a short shared seal and then extend only the suffix" {
  let start = 5120 + 100
  assert_eq(seal_plan(true, 5534, start, 0, 0), (5120, 0, 0))
  assert_eq(seal_plan(true, 29490, start, 5120, 4), (29184, 5120, 0))
  assert_eq(seal_plan(true, 30000, start, 29184, 5), (29696, 5120, 5))
  assert_eq(seal_plan(false, 30000, start, 29184, 5), (0, 0, 0))
  assert_eq(seal_plan(true, 30000, 0, 5120, 4), (29696, 0, 4))
}
