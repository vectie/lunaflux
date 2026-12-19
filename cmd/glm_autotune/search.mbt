///|
/// An adapter owns the physical effect (compile, prove, measure). It gets the
/// plan id and the exact scope key. Only qualified *whole* vectors can win.
/// Replaying an existing observation consumes no hardware budget.
fn evidence_key(scope : Json, plan : @tp.Plan) -> String {
  hash([scope.stringify(), describe(plan).stringify()])
}

///|
fn qualified(
  report : Json,
  id : String,
  key : String,
  source : String,
) -> (Score, String) raise {
  guard report
    is {
      "key": String(recorded),
      "receipt": {
        "plan": String(actual),
        "sha256": String(digest),
        "source": String(exported),
        ..
      },
      "ranks": [
        { "image": String(a), "exact": True, "memcheck": True, .. },
        { "image": String(b), "exact": True, "memcheck": True, .. },
      ],
      "rows": Array(rows),
      ..
    } &&
    id == actual &&
    recorded == key &&
    source == exported &&
    a == digest &&
    a == b &&
    digest.length() == 64 else {
    fail("incomplete or unrelated evidence for " + id)
  }
  (score(rows), digest)
}

///|
async fn search(spec : Json, cache : String, adapter : String) -> Json {
  guard spec
    is {
      "scope": {
        "source": String(source),
        "hardware": String(hw),
        "toolchain": String(tools),
        "contract": String(contract),
        "baseline": String(base_hash),
        "workload": String(work),
        ..
      } as scope,
      "history": String(history),
      "trace_reference": String(ref_id),
      "trace_baseline": String(base_id),
      "baseline": String(before),
      "reference": String(control),
      "budget": Number(limit, ..),
      ..
    } &&
    limit >= 0 &&
    limit == limit.to_int().to_double() &&
    base_hash.length() == 64 &&
    source.length() == 64 &&
    hw != "" &&
    tools != "" &&
    contract != "" &&
    work != "" else {
    fail("incomplete experiment")
  }
  guard read(before) is Array(b) && read(control) is Array(r) else {
    fail("missing controls")
  }
  let base = score(b)
  let tf = score(r, reference=true)
  guard base.prompts == tf.prompts else { fail("mismatched controls") }
  guard base.steps > 0 && base.answers != "" else {
    fail("unmeasured baseline")
  }
  let cost = profile(read(history), ref_id, base_id)
  @fs.mkdir(cache, recursive=true, allow_exist=true)
  let mut winner = incumbent
  let mut best = base
  let mut image = base_hash
  let mut remaining = limit.to_int()
  let attempts : Array[Json] = []
  let mut plans = propose(cost)
  let visited : Map[String, Bool] = Map([])
  visited[incumbent.name()] = true
  let mut first = true
  while true {
    if plans.is_empty() {
      first = false
      plans = neighbours(winner, cost, visited)
      if plans.is_empty() {
        break
      }
    }
    let plan = plans.remove(0)
    visited[plan.name()] = true
    let key = evidence_key(
      { "deployment": scope, "prompts": base.prompts, "answers": base.answers },
      plan,
    )
    let path = cache + "/" + key + ".json"
    let hit = @fs.exists(path)
    if !hit && remaining == 0 {
      continue
    }
    let report = if hit {
      read(path)
    } else {
      remaining -= 1
      @json.parse(output(adapter, [plan.name(), key]))
    }
    let (trial, digest) = qualified(report, plan.name(), key, source)
    if !hit {
      @fs.write_file(path + ".partial", report.stringify())
      @fs.rename(path + ".partial", path)
    }
    guard report is { "ranks": Array(ranks), .. } else { fail("missing ranks") }
    let feedback = prioritize(if first { plans } else { [] }, ranks)
    let reason = rejection(best, trial)
    attempts.push({
      "id": plan.name(),
      "key": key,
      "cached": hit,
      "image": digest,
      "score": ToJson::to_json(trial),
      "rejected": reason.unwrap_or(""),
      "probe": feedback,
      "gap_tps": gap(trial, tf),
    })
    if reason is None {
      best = trial
      winner = plan
      image = digest
    }
  }
  let selection : Json = {
    "selected": describe(winner),
    "image": image,
    "targets": targets(best),
    "baseline": ToJson::to_json(base),
    "reference": ToJson::to_json(tf),
    "score": ToJson::to_json(best),
    "trials": ToJson::to_json(attempts),
    "scope": scope,
    "gap_ms": ToJson::to_json(cost),
    "gap_tps": gap(best, tf),
    "required": requirements(best, tf),
  }
  @fs.write_file(cache + "/selected.partial", selection.stringify())
  @fs.rename(
    cache + "/selected.partial",
    cache + "/selected.json",
    replace=true,
  )
  selection
}
