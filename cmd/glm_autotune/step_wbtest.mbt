///|
test "complete generation step counts fallbacks and gaps once, gates every batch" {
  let rows = vector()
  let base = score(rows)
  rows.rev_in_place()
  let observed = step_cost(rows, base)
  assert_eq(observed.single, 24.0)
  assert_eq(observed.triple, 600.0)
  assert_eq(observed.ms, 2460.0 / 26.0)
  assert_eq(observed.residual_ms_per_step, 109.0 / 26.0)
  assert_eq(observed.observe_ms_per_step, 210.0 / 26.0)
  assert_eq(observed.pipeline_ms_per_step, 2141.0 / 26.0)
  assert_eq(observed.batch_decode_ms, [29520.0, 29520.0])
  let trial = {
    ..base,
    brief_tps: 26.0,
    batches: [26.0, 26.0],
    width3_ms: 91.0,
  }
  let fast = {
    ..observed,
    ms: 92.0,
    batch_ms: [92.0, 92.0],
    batch_decode_ms: [29000.0, 29000.0],
  }
  assert_true(rejection(base, trial, steps=(observed, fast)) is None)
  assert_true(
    rejection(base, { ..trial, width3_ms: 70.0, }, steps=(observed, observed))
    is Some("complete step regression"),
  )
  assert_true(
    rejection(base, { ..trial, answers: "other", }, steps=(observed, fast))
    is Some("output or workload mismatch"),
  )
  assert_true(
    step_rejection(observed, { ..fast, batch_decode_ms: [29000.0, 29520.0], })
    is Some(_),
  )
  assert_true(
    step_rejection(observed, { ..fast, batch_ms: [95.0, 90.0], }) is Some(_),
  )
}

///|
test "preserve faster delivery with slower steps, evict superseded routes" {
  let a : StepChoice = { id: "a", image: "image1", ms: 92.67, tps: 20.82, }
  let b : StepChoice = { id: "b", image: "image2", ms: 93.33, tps: 20.97, }
  let frontier = keep_tradeoff([b], a)
  assert_eq(frontier.map(p => p.id), ["a", "b"])
  assert_eq(keep_tradeoff(frontier, { ..a, ms: 95.0, }).length(), 2)
  assert_eq(keep_tradeoff(frontier, { ..b, ms: 91.0, }).map(p => p.id), ["b"])
}

///|
test "corrupted nested timers cannot contribute evidence" {
  for key in ["proposal_ms", "verification_ms", "one_ms"] {
    let rows = vector()
    let base = score(rows)
    guard rows.last() is Some(Object(row)) else { fail("fixture") }
    row[key] = 2500
    try step_cost(rows, base) catch {
      _ => ()
    } noraise {
      _ => fail("accepted inconsistent " + key)
    }
  }
}

///|
test "step mix weights rank maxima, joint plan inherits incumbent and learns from the wall" {
  let rows = vector()
  let old = step_cost(rows, score(rows))
  let mix = { ..old, single: 1.0, dual: 2.0, triple: 1.0, }
  fn ranks(d : Int32, t : Int32) -> Json {
    fn row(v : Int32) -> Json {
      {
        "n": 1,
        "retained_or_chunks": Json(v),
        "kda_output": 1,
        "body": 3,
        "moe": 1,
        "hc": 1,
        "sparse_output": 1,
      }
    }
    let rank : Json = { "window": { "widths": { "2": row(d), "3": row(t) } } }
    [rank, rank]
  }
  let result = opportunity(ranks(5, 5), ranks(7, 1), mix~)
  assert_eq(result.dsa, 0.0)
  let start = incumbent.with_triple().with_numerator()
  assert_eq(joint(start, result).name(), start.name())
  let cost = { ..result, dsa: 2.0, kda: 1.0, moe: 3.0, }
  let all = joint(start, cost)
  assert_eq(all.name(), "stripe-exp-three-staged-pairs")
  let probe : Json = { "kda_fraction": 0.05, "dsa_fraction": 0.18 }
  assert_eq(
    ablate(all, cost, probe, false)[0].name(),
    "packed-exp-three-staged-pairs",
  )
  assert_eq(ablate(all, cost, probe, true)[0].name(), "stripe-exp-three-staged")
  assert_eq(
    ablate(all, cost, { "kda_fraction": 0.05, "dsa_fraction": -0.1 }, false)[0].name(),
    "stripe-exp-three-pairs",
  )
}
