///|
/// Exposed duration of one joined interval. Each rank supplies one duration per
/// independent lane, followed by the *unhidden* collective service (no rank
/// wait). For inclusive traces, pass a single total lane per rank and zero
/// service. Durations share a unit, but do not need synchronized host clocks.
pub fn joined_cost(
  ranks : ArrayView[Array[Double]],
  service~ : Double,
) -> Double raise ParallelError {
  guard ranks.length() > 0 && service >= 0.0 && service.is_finite() else {
    raise Capacity
  }
  let mut critical = 0.0
  for lanes in ranks {
    guard lanes.length() > 0 else { raise Capacity }
    for t in lanes {
      guard t >= 0.0 && t.is_finite() else { raise Capacity }
      critical = Double::max(critical, t)
    }
  }
  guard (critical + service).is_finite() else { raise Capacity }
  critical + service
}
