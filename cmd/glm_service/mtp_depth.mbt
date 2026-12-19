///|
/// Request-local costs include proposal, target and any rollback. Count a
/// second trial only if the verifier reached it. Copying an exact suffix has
/// different costs and probabilities and never trains the neural estimator.
priv struct MtpDepth {
  mut one : Int32
  mut two : Int32
  mut first_hits : Int32
  mut reached : Int32
  mut second_hits : Int32
  mut one_ms : UInt64
  mut two_ms : UInt64
  mut one_peak : UInt64
  mut two_peak : UInt64
  after_hit : YieldHistory
  after_miss : YieldHistory
  mut last_hit : Bool
  mut copying : Bool
  mut copies : Int32
  mut copy_matched : Int32
  mut copy_ms : UInt64
}

///|
fn MtpDepth::new() -> Self {
  {
    one: 0,
    two: 0,
    first_hits: 0,
    reached: 0,
    second_hits: 0,
    one_ms: 0UL,
    two_ms: 0UL,
    one_peak: 0UL,
    two_peak: 0UL,
    after_hit: YieldHistory::new(),
    after_miss: YieldHistory::new(),
    last_hit: false,
    copying: false,
    copies: 0,
    copy_matched: 0,
    copy_ms: 0UL,
  }
}

///|
fn VerificationPolicy::adaptive(self : Self) -> Bool {
  self.strategy == "mtp" &&
  self.maximum_rows == 3 &&
  self.dynamic &&
  self.retain_first
}

///|
/// Estimate yield with Laplace smoothing. Revisit either neglected depth
/// on a square-root schedule, including when the initial probes were cold.
fn MtpDepth::choose(self : Self, cap : Int32) -> Int32 {
  if cap < 2 {
    return cap
  }
  let total = self.one + self.two
  if self.two == 0 {
    return 2
  }
  if self.one == 0 {
    return 1
  }
  if self.one.to_int64() * self.one.to_int64() < total.to_int64() {
    return 1
  }
  if self.two.to_int64() * self.two.to_int64() < total.to_int64() {
    return 2
  }
  let p = (self.first_hits + 1).to_double() / (total + 2).to_double()
  let q = (self.second_hits + 1).to_double() / (self.reached + 2).to_double()
  let first = self.one_ms.to_double() / self.one.to_double()
  let both = self.two_ms.to_double() / self.two.to_double()
  if (1.0 + p + p * q) * first >= (1.0 + p) * both {
    2
  } else {
    1
  }
}

///|
fn MtpDepth::record(
  self : Self,
  extra : Int32,
  matched : Int32,
  ms : UInt64,
) -> Unit {
  if self.copying {
    self.copying = false
    self.copies += 1
    self.copy_matched += matched
    self.copy_ms += ms
    return
  }
  self.context().observe(extra, matched)
  self.last_hit = matched > 0
  if matched > 0 {
    self.first_hits += 1
  }
  if extra == 1 {
    self.one += 1
    self.one_ms += ms
    self.one_peak = self.one_peak.max(ms)
  } else {
    self.two += 1
    self.two_ms += ms
    self.two_peak = self.two_peak.max(ms)
    if matched > 0 {
      self.reached += 1
    }
    if matched == 2 {
      self.second_hits += 1
    }
  }
}

///|
test "adaptive verification uses reached prefixes, measured cost and request-local history" {
  let policy = execution_policy({
    "verification": {
      "method": "mtp",
      "maximum_rows": 3,
      "retain_first": true,
      "dynamic": true,
      "lookback_tokens": 4096,
      "minimum_match": 4,
      "maximum_match": 12,
    },
  })
  assert_true(policy.replay(32) is CaptureRangeCollectives(3))
  assert_true(policy.transport is PackedTokenPairs)
  let s = VerificationSession::new(policy.verification.unwrap(), 1024, 16)
  assert_eq(s.depth.choose(2), 2)
  s.record(2, true, 110UL)
  assert_eq(s.depth.reached, 0)
  assert_eq(s.depth.choose(2), 1)
  s.record(1, false, 90UL)
  s.record(2, true, 110UL, retained=1)
  assert_eq(s.depth.reached, 1)
  s.depth.copying = true
  s.record(2, false, 60UL)
  assert_eq(s.depth.copy_matched, 2)
  assert_eq(s.depth.second_hits, 0)
  for _ in 0..<12 {
    s.record(1, false, 90UL)
    s.record(2, false, 100UL)
  }
  assert_eq(s.depth.choose(2), 2)
  assert_eq(s.depth.choose(1), 1)
  assert_eq(s.depth.choose(0), 0)
  for _ in 0..<12 {
    s.record(2, false, 220UL)
  }
  assert_eq(s.depth.choose(2), 1)
  s.retire(0UL, 0UL)
  assert_eq(s.depth.two + s.depth.one + s.depth.copies, 0)
}
