///|
/// Time one region at a fixed width. Average within each device first.
/// Cross-device absolute timestamps do not have a common origin.
fn exposed(ranks : Json, width : Int32, key : String) -> Double raise {
  guard ranks is Array(pair) && pair.length() == 2 else {
    fail("expected TP2 traces")
  }
  let times = []
  let mut expected = None
  for rank in pair {
    guard rank is Object(windows) else { fail("missing windows") }
    let samples : Map[String, Double] = Map([])
    let mut work = 0.0
    let mut count = 0.0
    for name, window in windows {
      guard window is { "widths": Object(widths), .. } else {
        fail("missing widths")
      }
      if widths.get(width.to_string()) is Some(Object(row)) {
        guard row.get("n") is Some(Number(n, ..)) &&
          n > 0 &&
          n.to_int().to_double() == n &&
          row.get(key) is Some(Number(ms, ..)) &&
          ms >= 0 else {
          fail("invalid inclusive time " + key)
        }
        work += ms * n
        count += n
        samples[name] = n
      }
    }
    guard count > 0 else { fail("empty width") }
    if expected is Some(peer) && peer != samples {
      fail("rank window or verification count mismatch")
    }
    expected = Some(samples)
    times.push([work / count])
  }
  @parallel.joined_cost(times, service=0.0)
}

///|
#derive(ToJson)
priv struct Opportunity {
  dsa : Double
  kda : Double
  body : Double
  moe : Double
  hc : Double
  partial : Double
}

///|
/// Rank alternative *experiments*, never declare a speedup by summing
/// overlapping counters. These substage measurements are inclusive.
fn opportunity(
  reference : Json,
  baseline : Json,
  mix? : StepCost,
) -> Opportunity raise {
  fn delta(key : String) -> Double raise {
    let triple = exposed(baseline, 3, key) - exposed(reference, 3, key)
    guard mix is Some(m) else { return triple }
    let dual = if m.dual > 0 {
      exposed(baseline, 2, key) - exposed(reference, 2, key)
    } else {
      0.0
    }
    (m.dual * dual + m.triple * triple) / (m.single + m.dual + m.triple)
  }
  {
    dsa: delta("retained_or_chunks"),
    kda: delta("kda_output"),
    body: delta("body"),
    moe: delta("moe"),
    hc: delta("hc"),
    partial: delta("sparse_output"),
  }
}

///|
/// After the cheap, separately compilable rewrites, search the one-axis
/// neighbours of the best qualified plan. A win opens another neighbourhood.
/// The prompt alternative is last because it has no width-three measurement.
fn neighbours(
  parent : @tp.Plan,
  cost : Opportunity,
  visited : Map[String, Bool],
  complete~ : Bool = false,
) -> Array[@tp.Plan] {
  let order : Array[(Double, @tp.Axis)] = [
    (cost.moe, Experts),
    (cost.hc, Connections),
    (cost.partial, Partial),
    (cost.dsa, Scores),
    (cost.kda, Output),
  ]
  if complete {
    order.append([(cost.dsa, StageAttention), (cost.kda, PairArithmetic)])
  }
  order.sort_by(fn(a, b) { b.0.compare(a.0) })
  let axes = order.filter_map(fn(entry) {
    if entry.0 > 0 {
      Some(entry.1)
    } else {
      None
    }
  })
  axes.push(Prefill)
  axes
  .map(axis => parent.alternate(axis))
  .filter(p => !visited.contains(p.name()))
}

///|
fn propose(cost : Opportunity) -> Array[@tp.Plan] {
  let plans = []
  let dsa = incumbent.with_numerator()
  let kda = incumbent.with_triple()
  if cost.dsa > 0 && cost.kda > 0 {
    plans.push(dsa.with_triple())
  }
  if cost.kda > cost.dsa && cost.kda > 0 {
    plans.push(kda)
  }
  if cost.dsa > 0 {
    plans.push(dsa)
  }
  if cost.kda <= cost.dsa && cost.kda > 0 {
    plans.push(kda)
  }
  plans
}
