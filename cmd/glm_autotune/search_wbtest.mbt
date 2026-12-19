///|
test "known bank recipes are reversible and lowering keeps layout readers paired" {
  assert_eq(
    incumbent.defines(Whole).join(" "),
    "-DLF_K32_INTERLEAVE -DLF_GATE_TRANSPOSE -DLF_K32_DOUBLE_BUFFER -DLF_RESIDENT_GRID -DLF_PROMPT_BALLOT -DLF_PROMPT_LOCAL -DLF_DIRECT_PARTIAL -DLF_DENSE_RETAIN -DLF_HC_NARROW -DLF_K32_STAGE -DLF_HC_OVERLAP -DLF_COMPACT_WORD",
  )
  let striped = @tp.Plan::parse("stripe-serial-masked")
  let flags = striped.defines(Body)
  assert_true(
    flags.contains("-DLF_CTA_BANK") && flags.contains("-DLF_CTA_WAVES"),
  )
  let plans = propose({
    dsa: 2.0,
    kda: 1.0,
    body: 4.0,
    moe: 0,
    hc: 0,
    partial: 0,
  })
  assert_eq(plans.length(), 3)
  for plan in plans {
    assert_eq(@tp.Plan::parse(plan.name()).name(), plan.name())
    assert_eq(incumbent.defines(Body), plan.defines(Body))
  }
  assert_eq(plans[0].defines(Dsa), plans[1].defines(Dsa))
  assert_true(plans[0].defines(Kda) != plans[1].defines(Kda))
  assert_true(
    propose({ dsa: 0, kda: -1.0, body: 2, moe: 0, hc: 0, partial: 0, }).is_empty(),
  )
}

///|
test "region extraction preserves preamble and rejects malformed units" {
  let prefix = "#define LF_PAIR_DECODE 1\n"
  let body = "text\n// LF_REGION_BEGIN kda\npack\nread\n// LF_REGION_END\n// LF_REGION_BEGIN dsa\nnorm\n// LF_REGION_END\n"
  let parts = @tp.regions(prefix + body)
  assert_eq(parts["kda"], prefix + "pack\nread\n")
  assert_eq(parts["dsa"], prefix + "norm\n")
  assert_false(parts["body"].contains("pack"))
  for
    input in [
      body,
      prefix + body + "// LF_REGION_BEGIN dsa\n",
      prefix + body + "// LF_REGION_END\n",
    ] {
    try @tp.regions(input) catch {
      _ => ()
    } noraise {
      _ => fail("accepted damaged export")
    }
  }
}

///|
test "scope, program and recipe partition evidence" {
  let a = evidence_key({ "device": "a" }, incumbent)
  assert_true(a != evidence_key({ "device": "b" }, incumbent))
  assert_true(a != evidence_key({ "device": "a" }, incumbent.with_numerator()))
  assert_true(hash(["a", "bc"]) != hash(["ab", "c"]))
}

///|
test "the lagging device decides follow-up priority" {
  let q = propose({ dsa: 1.8, kda: 1.4, body: 8, moe: 0, hc: 0, partial: 0, })
  ignore(q.remove(0))
  let result = prioritize(q, [
    { "probe": "dsa 3 94 0 10 8\nkda 3 0 0 8 7" },
    { "probe": "dsa 3 94 0 12 13\nkda 3 0 0 10 8" },
  ])
  assert_true(
    result
    is { "dsa_fraction": Number(a, ..), "kda_fraction": Number(b, ..), .. } &&
    a < 0 &&
    b > 0,
  )
  assert_true(
    q[0].uses_triple() && q[0].name() == incumbent.with_triple().name(),
  )
}

///|
test "the next neighbourhood inherits wins and never repeats a visited plan" {
  let winner = incumbent.with_triple().with_numerator()
  let cost : Opportunity = {
    dsa: 1.0,
    kda: 2.0,
    body: 8.0,
    moe: 3.0,
    hc: 0,
    partial: -1.0,
  }
  let seen : Map[String, Bool] = Map([])
  seen[winner.alternate(Output).name()] = true
  let queue = neighbours(winner, cost, seen)
  assert_eq(queue.map(p => p.name()), [
    "stripe-exp-three", "packed-serial-three", "packed-exp-three-basic-prompt",
  ])
  for p in queue {
    seen[p.name()] = true
  }
  assert_true(neighbours(winner, cost, seen).is_empty())
  assert_true(!neighbours(queue[0], cost, seen).is_empty())
}

///|
test "both ranks must measure the same three-row passes within a trace" {
  let a : Json = { "w": { "widths": { "3": { "n": 1, "body": 3 } } } }
  let b : Json = { "w": { "widths": { "3": { "n": 2, "body": 4 } } } }
  assert_eq(exposed([a, a], 3, "body"), 3.0)
  try exposed([a, b], 3, "body") catch {
    _ => ()
  } noraise {
    _ => fail("unmatched ranks")
  }
}

///|
test "strict adoption with end to end control, score identities and repeatability" {
  let old : Score = {
    brief_tps: 20.689,
    fixed_tps: 17.49,
    rounds: [20.1, 21.0],
    batches: [20.68, 20.69],
    width3_ms: 97.527,
    attempts: 2082,
    hits: 2436,
    tokens: 4674,
    wall_ms: 225912,
    prefill_ms: 15700,
    steps: 2230,
    answers: "a",
    prompts: "p",
  }
  let losing = {
    ..old,
    brief_tps: 20.613,
    fixed_tps: 17.59,
    attempts: 2101,
    hits: 2417,
    wall_ms: 226751,
  }
  assert_true(rejection(old, losing) is Some("whole-request regression"))
  let win = { ..old, brief_tps: 22.0, batches: [22.0, 22.0], width3_ms: 90.0, }
  assert_true(rejection(old, win) is None)
  assert_true(rejection(old, { ..win, answers: "b", }) is Some(_))
  assert_true(rejection(old, { ..win, batches: [22.0, 20.0], }) is Some(_))
  assert_true(rejection(old, { ..win, rounds: [19.99, 22.0], }) is Some(_))
  assert_true(rejection(old, { ..win, fixed_tps: 17.0, }) is Some(_))
  assert_true(rejection(old, { ..win, width3_ms: 99.0, }) is Some(_))
  try score([]) catch {
    _ => ()
  } noraise {
    _ => fail("empty evidence")
  }
}
