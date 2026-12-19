///|
/// Evaluate only after score has checked the complete request vector.
/// Clocks are request walls less prefill. The overlapping verification,
/// proposal and transport counters must never be charged a second time.
#derive(ToJson)
priv struct StepCost {
  ms : Double
  ms_per_token : Double
  single : Double
  dual : Double
  triple : Double
  batch_ms : Array[Double]
  batch_decode_ms : Array[Double]
  round_ms : Array[Double]
  verify_ms_per_step : Double
  single_ms_per_step : Double
  observe_ms_per_step : Double
  pipeline_ms_per_step : Double
  residual_ms_per_step : Double
}

///|
fn step_cost(rows : Array[Json], s : Score) -> StepCost raise {
  let count = Array::make(6, 0.0)
  let wall = Array::make(6, 0.0)
  let mut single = 0.0
  let mut dual = 0.0
  let mut triple = 0.0
  let mut verify = 0.0
  let mut fallback = 0.0
  let mut observe = 0.0
  for row in rows {
    guard row is { "variant": "brief", "ph": String(ph), .. } && ph != "warm" else {
      continue
    }
    guard row
      is {
        "seed": Number(seed, ..),
        "elapsed_ms": Number(t, ..),
        "prefill_ms": Number(f, ..),
        "singles": Number(n, ..),
        "one": Number(x, ..),
        "two": Number(y, ..),
        "verification_ms": Number(v, ..),
        "baseline_ms": Number(b, ..),
        "one_ms": Number(t1, ..),
        "two_ms": Number(t2, ..),
        "proposal_ms": Number(proposal, ..),
        ..
      } &&
      [n, x, y].all(i => i >= 0 && i.to_int().to_double() == i) &&
      t1 >= 0 &&
      t2 >= 0 &&
      v == t1 + t2 &&
      b >= 0 &&
      proposal >= 0 &&
      proposal <= v + b &&
      n + x + y > 0 else {
      fail("invalid step counters")
    }
    let i = seed.to_int() - 17 + (if ph == "main" { 0 } else { 3 })
    count[i] += n + x + y
    wall[i] += t - f
    single += n
    dual += x
    triple += y
    verify += v
    fallback += b
    observe += proposal
  }
  let decode = s.wall_ms - s.prefill_ms
  guard single + dual + triple == s.steps &&
    count.all(n => n > 0) &&
    wall.fold(init=0.0, fn(a, b) { a + b }) == decode else {
    fail("incomplete generation steps")
  }
  let batch_decode_ms = [0, 3].map(i => wall[i] + wall[i + 1] + wall[i + 2])
  {
    ms: decode / s.steps,
    ms_per_token: decode / s.tokens,
    single,
    dual,
    triple,
    batch_ms: [0, 3].map(i => {
      batch_decode_ms[i / 3] / (count[i] + count[i + 1] + count[i + 2])
    }),
    batch_decode_ms,
    round_ms: count.mapi((i, n) => wall[i] / n),
    verify_ms_per_step: verify / s.steps,
    single_ms_per_step: fallback / s.steps,
    // worker.mbt starts both timers *before* session.observe. No
    // subtracting peer wait, which overlaps different pipeline stages.
    observe_ms_per_step: observe / s.steps,
    pipeline_ms_per_step: (verify + fallback - observe) / s.steps,
    residual_ms_per_step: (decode - verify - fallback) / s.steps,
  }
}

///|
fn step_rejection(base : StepCost, trial : StepCost) -> String? {
  if trial.ms >= base.ms {
    return Some("complete step regression")
  }
  for i, ms in trial.batch_ms {
    if ms >= base.batch_ms[i] ||
      trial.batch_decode_ms[i] >= base.batch_decode_ms[i] {
      return Some("unconfirmed decode wall")
    }
  }
  None
}

///|
/// A shorter step may deliver fewer tokens. Keep all qualified tradeoffs
/// relative to the original control even if they cannot replace the winner.
#derive(ToJson)
priv struct StepChoice {
  id : String
  image : String
  ms : Double
  tps : Double
}

///|
fn keep_tradeoff(
  frontier : Array[StepChoice],
  next : StepChoice,
) -> Array[StepChoice] {
  if frontier.any(p => p.ms <= next.ms && p.tps >= next.tps) {
    return frontier
  }
  let choices = frontier.filter(p => p.ms < next.ms || p.tps > next.tps)
  choices.push(next)
  choices.sort_by(fn(a, b) { a.ms.compare(b.ms) })
  choices
}

///|
/// Select the first joint rewrite from *measured* positive gaps. Width-one
/// gaps are unknown. Their visits stay in the denominator.
fn step_axes(cost : Opportunity) -> Array[(Double, @tp.Axis)] {
  let axes : Array[(Double, @tp.Axis)] = [
    (cost.dsa, StageAttention),
    (cost.kda, PairArithmetic),
    (cost.moe, Experts),
  ]
  axes.sort_by(fn(x, y) { y.0.compare(x.0) })
  axes.filter(entry => entry.0 > 0)
}

///|
fn joint(start : @tp.Plan, cost : Opportunity) -> @tp.Plan {
  step_axes(cost).fold(init=start, fn(parent, entry) {
    parent.alternate(entry.1)
  })
}

///|
/// A joint regression calls for removing adverse measured changes first.
/// If only the combined result lost, isolate the unprobed bank. A winning
/// combination gets a leave-one-out check of its weakest measured axis.
/// Isolated percentages are ordering signals only, never saved milliseconds.
fn ablate(
  candidate : @tp.Plan,
  cost : Opportunity,
  probe : Json,
  improved : Bool,
) -> Array[@tp.Plan] {
  let axes = step_axes(cost)
  if probe
    is { "dsa_fraction": Number(d, ..), "kda_fraction": Number(k, ..), .. } {
    fn evidence(axis : @tp.Axis) -> Double {
      match axis {
        StageAttention => d
        PairArithmetic => k
        _ => if improved { Double::max(d, k) } else { 0.0 }
      }
    }
    axes.sort_by(fn(a, b) {
      let ord = evidence(a.1).compare(evidence(b.1))
      if ord == 0 {
        a.0.compare(b.0)
      } else {
        ord
      }
    })
  } else {
    axes.sort_by(fn(a, b) { a.0.compare(b.0) })
  }
  axes.map(entry => candidate.alternate(entry.1))
}
