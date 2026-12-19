///|
fn profile(
  doc : Json,
  ref_id : String,
  base_id : String,
  mix? : StepCost,
) -> Opportunity raise {
  guard doc is { "timeline": Object(traces), .. } &&
    traces.get(ref_id) is Some({ "ranks": reference, .. }) &&
    traces.get(base_id) is Some({ "ranks": baseline, .. }) else {
    fail("trace pair")
  }
  opportunity(reference, baseline, mix?)
}

///|
fn replay(doc : Json) -> Json raise {
  guard doc
    is {
      "reference": Array(r),
      "baseline": Array(b),
      "candidate": Array(c),
      ..
    } else {
    fail("campaign vectors")
  }
  let tf = score(r, reference=true)
  let old = score(b)
  let trial = score(c)
  guard old.prompts == tf.prompts else { fail("different request inputs") }
  let reason = rejection(old, trial)
  let selected = if reason is None { trial } else { old }
  {
    "reference": ToJson::to_json(tf),
    "baseline": ToJson::to_json(old),
    "candidate": ToJson::to_json(trial),
    "rejected": ToJson::to_json(reason),
    "selected": if reason is None {
      "candidate"
    } else {
      "baseline"
    },
    "targets": targets(selected),
    "gap_tps": gap(selected, tf),
    "required": requirements(selected, tf),
  }
}

///|
async fn read(path : String) -> Json {
  @json.parse(@fs.read_file(path).text())
}

///|
async fn main {
  let result : Json = match @env.args() {
    [_, "replay", path] => replay(read(path))
    [_, "tune", spec, cache, adapter] => search(read(spec), cache, adapter)
    [_, "collect", prefix, engine] if engine == "lf" || engine == "tf" =>
      ToJson::to_json(collect(prefix, engine == "tf"))
    [_, "score", path, engine] if engine == "lf" || engine == "tf" => {
      guard read(path) is Array(rows) else { fail("request vector") }
      ToJson::to_json(score(rows, reference=engine == "tf"))
    }
    [_, "plan", path, ref_id, base_id] => {
      let cost = profile(read(path), ref_id, base_id)
      {
        "incumbent": describe(incumbent),
        "inclusive_gap_ms": ToJson::to_json(cost),
        "experiments": ToJson::to_json(propose(cost).map(describe)),
      }
    }
    [_, "build", name, dir, cache, nvcc] =>
      build(@tp.Plan::parse(name), dir, cache, nvcc)
    [_, "build", name, dir, cache, nvcc, "--with-ptx"] =>
      build(@tp.Plan::parse(name), dir, cache, nvcc, portable_object=true)
    _ =>
      fail(
        "plan TRACE REF BASE | build PLAN EXPORT CACHE NVCC [--with-ptx] | replay CAMPAIGN | collect PREFIX tf/lf | score ROWS tf/lf | tune SPEC CACHE ADAPTER",
      )
  }
  println(result.stringify())
}
