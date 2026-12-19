///|
fn vector() -> Array[Json] {
  let rows : Array[Json] = []
  for ph in ["warm", "main", "extra"] {
    for seed in [17, 18, 19] {
      for v in ["sample64", "greedy64", "brief"] {
        for task in ["majority", "interval", "coverage", "boundary"] {
          if v != "brief" && task != "boundary" {
            continue
          }
          rows.push({
            "http": 200,
            "done": true,
            "elapsed_ms": if ph == "warm" {
              64000
            } else {
              2560
            },
            "ph": Json(ph),
            "seed": Json(seed),
            "variant": Json(v),
            "task": Json(task),
            "usage": {
              "cached_tokens": 0,
              "prompt_tokens": 7,
              "completion_tokens": 64,
              "total_tokens": 71,
            },
            "finish": "length",
            "answer": "test",
            "decode_digest": 1,
            "attempted": 25,
            "matched": 37,
            "proposed": 50,
            "singles": 1,
            "one": 0,
            "two": 25,
            "two_ms": 2250,
            "one_ms": 0,
            "proposal_ms": 210,
            "verification_ms": 2250,
            "baseline_ms": 101,
            "prefill_ms": 100,
          })
        }
      }
    }
  }
  rows
}

///|
test "warmups are checked but excluded, both modes and both batches survive reordering" {
  let rows = vector()
  let s = score(rows)
  assert_eq(s.rounds, [25.0, 25.0, 25.0, 25.0, 25.0, 25.0])
  assert_eq(s.batches, [25.0, 25.0])
  assert_eq(s.width3_ms, 90.0)
  assert_eq(s.fixed_tps, 25.0)
  assert_eq(s.tokens, 1536.0)
  rows.rev_in_place()
  assert_eq(score(rows).answers, s.answers)
  guard rows[0] is Object(row) else { fail("fixture") }
  row["decode_digest"] = 2
  assert_true(rejection(s, score(rows)) is Some("output or workload mismatch"))
  rows[0] = rows[1]
  try score(rows) catch {
    _ => ()
  } noraise {
    _ => fail("duplicate case")
  }
}

///|
test "no change in work makes throughput gap entirely a step cost" {
  let s = score(vector())
  let slow = { ..s, brief_tps: 12.5, wall_ms: s.wall_ms * 2, }
  guard gap(slow, s)
    is {
      "front": Number(f, ..),
      "cost_per_step": Number(c, ..),
      "steps_per_token": Number(n, ..),
      "total": Number(g, ..),
      ..
    } else {
    fail("gap")
  }
  assert_eq(f, 0.0)
  assert_eq(n, 0.0)
  assert_true((c - g).abs() < 1.0e-10)
  assert_eq(g, 12.5)
  guard requirements(slow, s)
    is { "at_fixed_work": [{ "max_step_ms": Number(ms, ..), .. }, ..], .. } else {
    fail("budget")
  }
  assert_true((ms * s.steps + s.prefill_ms - s.wall_ms).abs() < 1.0e-8)
}

///|
test "reject incomplete peer, different linked module, cache or source" {
  let digest = hash(["image"])
  let rank : Json = { "image": Json(digest), "exact": true, "memcheck": true }
  let report : Json = {
    "receipt": { "plan": "p", "sha256": Json(digest), "source": "s" },
    "key": "k",
    "ranks": [rank, rank],
    "rows": ToJson::to_json(vector()),
  }
  let (_, image) = qualified(report, "p", "k", "s")
  assert_eq(image, digest)
  for
    (plan, key, source) in [
      ("wrong", "k", "s"),
      ("p", "wrong", "s"),
      ("p", "k", "wrong"),
    ] {
    try qualified(report, plan, key, source) catch {
      _ => ()
    } noraise {
      _ => fail("unrelated evidence")
    }
  }
  guard report is Object(fields) else { fail("fixture") }
  for
    other in [
      { "image": Json(digest), "exact": true, "memcheck": false },
      { "image": "wrong", "exact": true, "memcheck": true },
    ] {
    fields["ranks"] = [rank, other]
    try qualified(report, "p", "k", "s") catch {
      _ => ()
    } noraise {
      _ => fail("invalid peer")
    }
  }
}
