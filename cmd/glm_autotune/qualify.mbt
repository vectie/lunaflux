///|
/// End-to-end scores are aggregated from request walls. Do not add inclusive
/// counters to the wall or average individual request rates.
#derive(ToJson)
priv struct Score {
  brief_tps : Double
  fixed_tps : Double
  rounds : Array[Double]
  batches : Array[Double]
  width3_ms : Double
  attempts : Double
  hits : Double
  tokens : Double
  wall_ms : Double
  prefill_ms : Double
  steps : Double
  answers : String
  prompts : String
}

///|
fn case_id(
  phase : String,
  seed : Double,
  variant : String,
  task : String,
) -> String {
  "\{phase}:\{seed}:\{variant}:\{task}"
}

///|
fn required_cases() -> Array[String] {
  let keys = []
  for phase in ["warm", "main", "extra"] {
    for seed in [17.0, 18.0, 19.0] {
      for kind in ["sample64", "greedy64"] {
        keys.push(case_id(phase, seed, kind, "boundary"))
      }
      for task in ["majority", "interval", "coverage", "boundary"] {
        keys.push(case_id(phase, seed, "brief", task))
      }
    }
  }
  keys
}

///|
fn score(rows : Array[Json], reference~ : Bool = false) -> Score raise {
  let table : Map[String, Json] = Map([])
  for row in rows {
    guard row
      is {
        "task": String(task),
        "seed": Number(seed, ..),
        "variant": String(v),
        "ph": String(p),
        ..
      } else {
      fail("unknown request")
    }
    let id = case_id(p, seed, v, task)
    guard !table.contains(id) else { fail("duplicate " + id) }
    table[id] = row
  }
  let keys = required_cases()
  guard table.length() == keys.length() else {
    fail("incomplete request vector")
  }
  let answers = []
  let prompts = []
  let mut brief = 0.0
  let mut ms = 0.0
  let mut fixed = 0.0
  let mut fixed_ms = 0.0
  let mut triples = 0.0
  let mut triple_ms = 0.0
  let mut attempts = 0.0
  let mut singles = 0.0
  let mut hits = 0.0
  let mut front = 0.0
  let rounds = []
  let batches = []
  let mut round_tokens = 0.0
  let mut round_ms = 0.0
  let mut batch_tokens = 0.0
  let mut batch_ms = 0.0
  for id in keys {
    guard table.get(id)
      is Some(
        {
          "http": 200,
          "done": True,
          "elapsed_ms": Number(t, ..),
          "ph": String(p),
          "task": String(task),
          "variant": String(v),
          "finish": String(finish),
          "answer": String(answer),
          "usage": {
            "completion_tokens": Number(n, ..),
            "prompt_tokens": Number(prompt, ..),
            "total_tokens": Number(total, ..),
            ..
          },
          ..
        },
      ) &&
      t > 0 &&
      n > 0 &&
      n.to_int().to_double() == n &&
      total == prompt + n &&
      prompt.to_int().to_double() == prompt &&
      prompt > 0 else {
      fail("bad response " + id)
    }
    let row = table[id]
    prompts.push("\{id}/\{prompt}")
    if reference {
      guard row
        is {
          "usage": { "prompt_tokens_details": { "cached_tokens": 0, .. }, .. },
          "ttft_ms": Number(tt, ..),
          "rounds": Number(r, ..),
          ..
        } &&
        r > 0 &&
        tt >= 0 &&
        tt < t else {
        fail("bad reference counters")
      }
      if p != "warm" && v == "brief" {
        attempts += r
        front += tt
      }
      answers.push(
        ToJson::to_json([id, finish, answer, n.to_string()]).stringify(),
      )
    } else {
      guard row
        is {
          "usage": { "cached_tokens": 0, .. },
          "decode_digest": Number(digest, ..),
          "attempted": Number(a, ..),
          "matched": Number(h, ..),
          "proposed": Number(proposed, ..),
          "singles": Number(s, ..),
          "one": Number(one, ..),
          "two": Number(two, ..),
          "two_ms": Number(duration, ..),
          "prefill_ms": Number(f, ..),
          ..
        } &&
        a == one + two &&
        proposed == one + 2 * two &&
        h <= proposed &&
        one >= 0 &&
        two >= 0 &&
        s >= 0 &&
        h >= 0 &&
        duration >= 0 &&
        duration <= t &&
        f >= 0 &&
        f < t else {
        fail("bad TP counters " + id)
      }
      answers.push(
        ToJson::to_json([id, finish, answer, n.to_string(), digest.to_string()]).stringify(),
      )
      if p != "warm" && v == "brief" {
        triples += two
        triple_ms += duration
        attempts += a
        singles += s
        hits += h
        front += f
      }
    }
    if v != "brief" && (n != 64 || finish != "length") {
      fail("invalid fixed vector")
    }
    if p == "warm" {
      continue
    }
    if v != "brief" {
      fixed += n
      fixed_ms += t
      continue
    }
    brief += n
    ms += t
    batch_ms += t
    batch_tokens += n
    round_tokens += n
    round_ms += t
    if task == "boundary" {
      rounds.push(1000.0 * round_tokens / round_ms)
      round_ms = 0.0
      round_tokens = 0.0
      if rounds.length() % 3 == 0 {
        batches.push(1000.0 * batch_tokens / batch_ms)
        batch_ms = 0.0
        batch_tokens = 0.0
      }
    }
  }
  guard reference || (triples > 0 && triple_ms > 0) else {
    fail("missing triple measurements")
  }
  {
    brief_tps: 1000 * brief / ms,
    fixed_tps: 1000 * fixed / fixed_ms,
    rounds,
    batches,
    width3_ms: if reference {
      0.0
    } else {
      triple_ms / triples
    },
    attempts,
    hits,
    tokens: brief,
    wall_ms: ms,
    prefill_ms: front,
    steps: attempts + singles,
    answers: hash(answers),
    prompts: hash(prompts),
  }
}

///|
/// Exact incumbent compatibility is stricter than retaining a quiz score.
/// Require independent confirmation in *both* timed batches and protect
/// fixed-output throughput. A lower mean cost per attempt alone cannot win.
fn rejection(
  base : Score,
  trial : Score,
  steps? : (StepCost, StepCost),
) -> String? {
  if trial.prompts != base.prompts || trial.answers != base.answers {
    return Some("output or workload mismatch")
  }
  if trial.brief_tps <= base.brief_tps {
    return Some("whole-request regression")
  }
  if trial.fixed_tps < base.fixed_tps {
    return Some("fixed-output regression")
  }
  if steps is Some((before, after)) {
    if step_rejection(before, after) is Some(reason) {
      return Some(reason)
    }
  } else if trial.width3_ms > base.width3_ms {
    return Some("three-row regression")
  }
  for i, v in trial.batches {
    if v <= base.batches[i] {
      return Some("unconfirmed batch")
    }
  }
  if trial.rounds.any(v => v <= 20) {
    return Some("round below floor")
  }
  None
}

///|
fn targets(s : Score) -> Json {
  {
    "three_row": s.width3_ms <= 92.94,
    "stable": s.rounds.all(v => v > 20.0),
    "stretch": s.brief_tps >= 25.0,
  }
}
