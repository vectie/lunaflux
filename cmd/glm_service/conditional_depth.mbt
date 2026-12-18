///|
/// Conditional yield uses only verified prefixes. A first-token miss
/// contributes no observation to the conditional second-token rate.
priv struct YieldHistory {
  mut trials : Int32
  mut first : Int32
  mut deep : Int32
  mut reached : Int32
  mut both : Int32
}

///|
fn YieldHistory::new() -> YieldHistory {
  { trials: 0, first: 0, deep: 0, reached: 0, both: 0, }
}

///|
fn YieldHistory::observe(
  self : YieldHistory,
  extra : Int32,
  matched : Int32,
) -> Unit {
  self.trials += 1
  if matched > 0 {
    self.first += 1
  }
  if extra == 2 {
    self.deep += 1
    if matched > 0 {
      self.reached += 1
    }
    if matched == 2 {
      self.both += 1
    }
  }
}

///|
fn MtpDepth::context(self : MtpDepth) -> YieldHistory {
  if self.last_hit {
    self.after_hit
  } else {
    self.after_miss
  }
}

///|
/// Pool measured launch costs within a request, but predict yield separately
/// after a miss and a hit. Reprobe a neglected depth on a square-root budget.
fn MtpDepth::next_depth(self : MtpDepth, cap : Int32) -> Int32 {
  if cap < 2 {
    return cap
  }
  let h = self.context()
  let shallow = h.trials - h.deep
  if h.deep.to_int64() * h.deep.to_int64() <= h.trials.to_int64() {
    return 2
  }
  if shallow.to_int64() * shallow.to_int64() < h.trials.to_int64() {
    return 1
  }
  let first = (h.first + 1).to_double() / (h.trials + 2).to_double()
  let second = (h.both + 1).to_double() / (h.reached + 2).to_double()
  let marginal = self.two_ms.to_double() / self.two.to_double() -
    self.one_ms.to_double() / self.one.to_double()
  if first * second * self.one_ms.to_double() >=
    (1.0 + first) * marginal * self.one.to_double() {
    2
  } else {
    1
  }
}

///|
test "conditional yield separates misses, never credits unreachable drafts and respects page cap" {
  let h = MtpDepth::new()
  assert_eq(h.next_depth(0), 0)
  assert_eq(h.next_depth(1), 1)
  assert_eq(h.next_depth(2), 2)
  for _ in 0..<12 {
    h.record(2, 0, 110UL)
    h.record(1, 0, 90UL)
  }
  assert_eq(h.after_miss.reached, 0)
  assert_eq(h.next_depth(2), 1)
  for _ in 0..<12 {
    h.record(2, 2, 110UL)
    h.record(1, 1, 90UL)
  }
  assert_eq(h.next_depth(2), 2)
  h.record(2, 0, 110UL)
  assert_eq(h.next_depth(2), 1)
}

///|
/// Shrink sparse contexts toward the request-wide yield, then compare
/// marginal cost per additional accepted token. Page ends supply natural
/// shallow timing samples. Do not shorten productive chains just to refresh
/// the shallow arm. A missed first draft censors the second draft.
fn MtpDepth::pooled_choice(self : MtpDepth, cap : Int32) -> Int32 {
  if cap < 2 {
    return cap
  }
  let h = self.context()
  let total = self.one + self.two
  if h.deep.to_int64() * h.deep.to_int64() <= h.trials.to_int64() {
    return 2
  }
  if self.one == 0 {
    return if h.first == 0 { 1 } else { 2 }
  }
  let first = (self.first_hits + 1).to_double() / (total + 2).to_double()
  let second = (self.second_hits + 1).to_double() /
    (self.reached + 2).to_double()
  let p = (h.first.to_double() + 2.0 * first) / (h.trials + 2).to_double()
  let q = (h.both.to_double() + 2.0 * second) / (h.reached + 2).to_double()
  let shallow = self.one_ms.to_double() / self.one.to_double()
  let deep = self.two_ms.to_double() / self.two.to_double()
  // Optimism only on the unobserved second hit. One posterior standard
  // deviation keeps sparse, promising contexts from locking into depth one.
  let uncertainty = (q * (1.0 - q) / (h.reached + 3).to_double()).sqrt()
  let expected = p * Double::min(q + uncertainty, 1.0)
  if expected * shallow >= (1.0 + p) * (deep - shallow) {
    2
  } else {
    1
  }
}

///|
test "pooled estimator observes page caps, second hits and marginal latency" {
  for (matches, cost, expected) in [(0, 100UL, 1), (2, 100UL, 2), (2, 180UL, 1)] {
    let h = MtpDepth::new()
    assert_eq(h.pooled_choice(0), 0)
    assert_eq(h.pooled_choice(1), 1)
    assert_eq(h.pooled_choice(2), 2)
    for _ in 0..<16 {
      h.record(2, matches, cost)
      h.record(1, matches.min(1), 90UL)
    }
    assert_eq(h.pooled_choice(2), expected)
  }
}
