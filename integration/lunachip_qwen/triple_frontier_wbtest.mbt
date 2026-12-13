///|
test "triple verification publishes the first correction or the bonus, then repairs KV" {
  for
    (a, b, c, expected) in [
      (99, 2, 3, [99]),
      (1, 99, 3, [1, 99]),
      (1, 2, 3, [1, 2, 3]),
      (151645, 2, 3, [151645]),
      (1, 151643, 3, [1, 151643]),
      (1, 2, 151645, [1, 2, 151645]),
    ] {
    let f = SpeculativeFrontier::new([7, 8], 6, 8)
    let e = f.begin_triple(1, 2)
    assert_eq(f.commit_triple(e, a, b, c), expected.length())
    assert_eq(f.committed_kv_end(), 1 + expected.length())
    assert_eq(f.tokens().to_owned(), [7, 8] + expected)
    if expected.last().unwrap() >= 151643 {
      assert_true(f.done())
    } else {
      let next = f.begin_triple(4, 5)
      assert_eq(f.commit_triple(next, 4, 5, 6), 3)
      assert_eq(f.tokens().to_owned(), [7, 8] + expected + [4, 5, 6])
      assert_eq(f.committed_kv_end(), f.position())
    }
  }
}

///|
test "triple validation is atomic across wrong width, cancellation, invalid unused lane and tail" {
  let f = SpeculativeFrontier::new([10], 3, 4)
  try f.begin_triple(1, 151936) catch {
    InvalidProposal => ()
    e => raise e
  } noraise {
    _ => fail("bad proposal")
  }
  let old = f.begin_triple(1, 2)
  f.abort(old)
  let e = f.begin_triple(1, 2)
  try f.commit_triple(old, 1, 2, 3) catch {
    NoWindow => ()
    e => raise e
  } noraise {
    _ => fail("stale")
  }
  try f.commit(e, 1, Some(2)) catch {
    InvalidCompletion => ()
    e => raise e
  } noraise {
    _ => fail("missing target")
  }
  try f.commit_triple(e, 8, 9, -1) catch {
    InvalidCompletion => ()
    e => raise e
  } noraise {
    _ => fail("bad discarded result")
  }
  assert_eq(f.tokens().to_owned(), [10])
  assert_eq(f.committed_kv_end(), 0)
  assert_eq(f.commit_triple(e, 8, 9, 10), 1)
  try f.begin_triple(1, 2) catch {
    InvalidProposal => ()
    e => raise e
  } noraise {
    _ => fail("tail")
  }
  let short = f.begin(Some(9))
  try f.commit_triple(short, 9, 10, 11) catch {
    InvalidCompletion => ()
    e => raise e
  } noraise {
    _ => fail("overrun")
  }
  assert_eq(f.commit(short, 9, Some(10)), 2)
  assert_true(f.done())
  assert_eq(f.tokens().to_owned(), [10, 8, 9, 10])
}
