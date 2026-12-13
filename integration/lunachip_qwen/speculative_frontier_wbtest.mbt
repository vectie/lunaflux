///|
test "single candidate frontier publishes exact target prefix and fences stale completion" {
  let f = SpeculativeFrontier::new([11], 6, 8)
  let a = f.begin(Some(30))
  assert_eq(f.commit(a, 20, Some(31)), 1)
  assert_eq(f.tokens().to_owned(), [11, 20])
  assert_eq(f.committed_kv_end(), 1)
  let a = f.begin(Some(21))
  assert_eq(f.commit(a, 21, Some(22)), 2)
  assert_eq(f.tokens().to_owned(), [11, 20, 21, 22])
  assert_eq(f.committed_kv_end(), 3)
  let stale = f.begin(Some(23))
  f.abort(stale)
  assert_eq(f.committed_kv_end(), 3)
  assert_eq(f.generated(), 3)
  let a = f.begin(None)
  try f.commit(stale, 23, None) catch {
    _ => ()
  } noraise {
    _ => fail("stale completion")
  }
  try f.commit(a, 23, Some(24)) catch {
    _ => ()
  } noraise {
    _ => fail("wrong shape")
  }
  assert_eq(f.generated(), 3)
  assert_eq(f.commit(a, 151645, None), 1)
  assert_true(f.done())
  assert_eq(f.tokens().to_owned(), [11, 20, 21, 22, 151645])
  assert_eq(f.committed_kv_end(), 4)
}

///|
test "speculative eos and length limits never publish the unverified second row" {
  let tail = SpeculativeFrontier::new([4, 5], 1, 3)
  try tail.begin(Some(6)) catch {
    _ => ()
  } noraise {
    _ => fail("tail must be single")
  }
  let a = tail.begin(None)
  assert_eq(tail.commit(a, 6, None), 1)
  assert_true(tail.done())
  let eos = SpeculativeFrontier::new([4], 2, 3)
  let a = eos.begin(Some(151645))
  assert_eq(eos.commit(a, 151645, Some(99)), 1)
  assert_eq(eos.tokens().to_owned(), [4, 151645])
  assert_eq(eos.committed_kv_end(), 1)
  let bonus = SpeculativeFrontier::new([4], 2, 3)
  let a = bonus.begin(Some(5))
  assert_eq(bonus.commit(a, 5, Some(151645)), 2)
  assert_true(bonus.done())
  assert_eq(bonus.committed_kv_end(), 2)
}

///|
test "speculative frontier bounds reject overflow and concurrent windows" {
  for
    (generation, context) in [
      (0, 4),
      (2147483647, 64),
      (1, -1),
      (1, 65),
      (4, 4),
    ] {
    try SpeculativeFrontier::new([1], generation, context) catch {
      _ => ()
    } noraise {
      _ => fail("invalid frontier bounds")
    }
  }
  let f = SpeculativeFrontier::new([1], 2, 3)
  let epoch = f.begin(Some(2))
  try f.begin(None) catch {
    _ => ()
  } noraise {
    _ => fail("overlapping window")
  }
  try f.commit(epoch, 2, Some(151936)) catch {
    _ => ()
  } noraise {
    _ => fail("invalid bonus")
  }
  assert_eq(f.tokens().to_owned(), [1])
  assert_eq(f.committed_kv_end(), 0)
  assert_eq(f.commit(epoch, 2, Some(3)), 2)
  try f.begin(None) catch {
    _ => ()
  } noraise {
    _ => fail("completed frontier")
  }
}
