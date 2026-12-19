///|
/// Exclude at most one stall per width from the decision. Keep every
/// observation in telemetry and require two other measurements first.
fn typical_cost(total : UInt64, peak : UInt64, n : Int32) -> Double {
  if n > 2 {
    (total - peak).to_double() / (n - 1).to_double()
  } else {
    total.to_double() / n.to_double()
  }
}

///|
/// Pool only observations from the other context into the prior. The
/// exploration schedule already probes uncertain second tokens, so use
/// posterior mean yield rather than adding an optimism bonus at every step.
fn MtpDepth::marginal_choice(self : MtpDepth, cap : Int32) -> Int32 {
  if cap < 2 {
    return cap
  }
  let h = self.context()
  let other = if self.last_hit { self.after_miss } else { self.after_hit }
  if h.deep.to_int64() * h.deep.to_int64() <= h.trials.to_int64() {
    return 2
  }
  if self.one == 0 {
    return 1
  }
  let first = (other.first + 1).to_double() / (other.trials + 2).to_double()
  let second = (other.both + 1).to_double() / (other.reached + 2).to_double()
  let p = (h.first.to_double() + 2.0 * first) / (h.trials + 2).to_double()
  let q = (h.both.to_double() + 2.0 * second) / (h.reached + 2).to_double()
  let shallow = typical_cost(self.one_ms, self.one_peak, self.one)
  let deep = typical_cost(self.two_ms, self.two_peak, self.two)
  if p * q * shallow >= (1.0 + p) * (deep - shallow) {
    2
  } else {
    1
  }
}

///|
test "marginal depth ignores an isolated stall but tracks repeated ones" {
  let h = MtpDepth::new()
  assert_eq(h.marginal_choice(2), 2)
  assert_eq(h.marginal_choice(1), 1)
  assert_eq(h.marginal_choice(0), 0)
  for _ in 0..<12 {
    h.record(1, 1, 80UL)
    h.record(2, 2, 96UL)
  }
  h.record(2, 2, 1400UL)
  assert_eq(h.marginal_choice(2), 2)
  h.record(2, 2, 1400UL)
  assert_eq(h.marginal_choice(2), 1)
  let m = MtpDepth::new()
  for _ in 0..<16 {
    m.record(1, 0, 80UL)
    m.record(2, 0, 96UL)
  }
  assert_eq(m.after_miss.reached, 0)
  assert_eq(m.marginal_choice(2), 1)
}
