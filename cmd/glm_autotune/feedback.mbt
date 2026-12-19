///|
/// Paired probes inform the next experiment, never adoption. Preserve both
/// ranks and compare the slower side. The sums are over the same ordered
/// workload, excluding the prefill / non-specialized cases for KDA.
fn probe_delta(ranks : Array[Json], region : String) -> Double? raise {
  let old = []
  let trial = []
  let mut shapes = None
  for rank in ranks {
    guard rank is { "probe": String(text), .. } else { return None }
    let mut a = 0.0
    let mut b = 0.0
    let ids = []
    for line in text.split("\n") {
      guard line.split(" ").to_array() is [part, rows, extent, round, x, y] &&
        part == region else {
        continue
      }
      if part == "kda" && rows != "3" {
        continue
      }
      guard @json.parse(x.to_owned()) is Number(t0, ..) &&
        @json.parse(y.to_owned()) is Number(t1, ..) &&
        t0 > 0 &&
        t1 > 0 else {
        fail("bad paired probe")
      }
      ids.push("\{rows}:\{extent}:\{round}")
      a += t0
      b += t1
    }
    if ids.is_empty() {
      return None
    }
    if shapes is Some(prev) && prev != ids {
      fail("unmatched paired probe")
    }
    shapes = Some(ids)
    old.push([a])
    trial.push([b])
  }
  let base = @parallel.joined_cost(old, service=0.0)
  Some((base - @parallel.joined_cost(trial, service=0.0)) / base)
}

///|
/// Schedule the better isolated change first when the combined solution
/// exposes one losing region. No cross-machine clock subtraction.
fn prioritize(plans : Array[@tp.Plan], ranks : Array[Json]) -> Json raise {
  guard probe_delta(ranks, "dsa") is Some(dsa) &&
    probe_delta(ranks, "kda") is Some(kda) else {
    return null
  }
  if plans.length() == 2 {
    let prefer_kda = kda > dsa
    if plans[0].uses_triple() != prefer_kda {
      let next = plans[0]
      plans[0] = plans[1]
      plans[1] = next
    }
  }
  { "dsa_fraction": dsa, "kda_fraction": kda }
}

///|
/// Decompose throughput without treating hit density as a kernel time.
fn gap(s : Score, control : Score) -> Json {
  let c = (s.wall_ms - s.prefill_ms) / s.steps
  let c0 = (control.wall_ms - control.prefill_ms) / control.steps
  let n = s.steps / s.tokens
  let n0 = control.steps / control.tokens
  let scale = s.brief_tps * control.brief_tps / 1000.0
  {
    "front": (s.prefill_ms / s.tokens - control.prefill_ms / control.tokens) *
    scale,
    "cost_per_step": (c - c0) * (n + n0) * 0.5 * scale,
    "steps_per_token": (n - n0) * (c + c0) * 0.5 * scale,
    "total": control.brief_tps - s.brief_tps,
  }
}

///|
/// Hold the actual token sequence, front end and step count fixed. This
/// counterfactual reports the reduction needed across *all* decode steps.
/// An inclusive substage gap is never treated as recoverable wall time.
fn requirements(s : Score, control : Score) -> Json {
  let current = (s.wall_ms - s.prefill_ms) / s.steps
  fn at(tps : Double) -> Json {
    let allowed = (s.tokens * 1000.0 / tps - s.prefill_ms) / s.steps
    {
      "tps": tps,
      "max_step_ms": allowed,
      "cut_ms_per_step": Double::max(0.0, current - allowed),
    }
  }
  {
    "step_ms": current,
    "tokens_per_step": s.tokens / s.steps,
    "reference_step_ms": (control.wall_ms - control.prefill_ms) / control.steps,
    "reference_tokens_per_step": control.tokens / control.steps,
    "at_fixed_work": [at(25.0), at(control.brief_tps), at(27.0)],
  }
}
