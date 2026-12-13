///|
fn selected_case(row : Json, target : Int32) -> (String, String, Int32) raise {
  guard row
    is {
      "case_id": String(id),
      "input_token_ids": Array(tokens),
      "input_token_ids_sha256": String(digest),
      ..
    } &&
    tokens.length() >= target else {
    fail("source chat too short for profile")
  }
  if target == 0 || target == tokens.length() {
    return (id, digest, tokens.length())
  }
  guard target >= 7 else { fail("chat suffix would be lost") }
  let shaped = tokens[:target - 7].to_owned()
  shaped.append(tokens[tokens.length() - 7:].to_owned())
  (id + "-i" + target.to_string(), identity(shaped.map(token_id)), target)
}

///|
priv struct Timings {
  ttft : Array[Double]
  latency : Array[Double]
  intervals : Array[Double]
}

///|
fn observation(v : Json) -> Double raise {
  let x : Double = @json.from_json(v)
  guard x.is_finite() && x >= 0.0 else { fail("invalid timing") }
  x
}

///|
fn verify_row(
  doc : Json,
  profile : Profile,
  engine : String,
  trial : Int32,
  ordinal : Int32,
  selected : (String, String, Int32),
  timings : Timings,
) -> String raise {
  let (id, digest, n) = selected
  guard doc is Object(row) &&
    text(row, "schema") == "lunaflux.qwen3-comparison-request.v1" &&
    text(row, "engine") == engine &&
    text(row, "profile") == profile.name &&
    text(row, "sampling") == "greedy" &&
    text(row, "case_id") == id &&
    number(row, "trial_ordinal", 0, 3) == trial &&
    number(row, "request_ordinal", 0, 65535) == ordinal &&
    number(row, "input_tokens", 1, 131072) == n &&
    text(row, "input_token_ids_sha256") == digest &&
    number(row, "concurrency", 1, 32) == profile.concurrency &&
    number(row, "output_token_limit", 1, 2147483647) == profile.output &&
    number(row, "output_tokens", 1, 2147483647) == profile.output &&
    field(row, "ok") is True &&
    field(row, "output_count_consistent") is True &&
    valid_sha(text(row, "output_token_ids_sha256")) else {
    fail(
      "archived request incomplete, inconsistent or bound to different inputs",
    )
  }
  let reported = field(row, "server_reported_output_tokens")
  guard reported is Null || reported == Json(profile.output) else {
    fail("invalid server token count")
  }
  let ttft = observation(field(row, "ttft_millis"))
  let elapsed = observation(field(row, "e2e_millis"))
  let exact : Bool = @json.from_json(field(row, "token_timing_exact"))
  guard elapsed >= ttft &&
    field(row, "inter_token_latency_millis") is Array(samples) &&
    samples.length() == profile.output - 1 &&
    exact ==
    (number(row, "stream_chunk_count", 1, profile.output) == profile.output) else {
    fail("inconsistent archived timings")
  }
  timings.ttft.push(ttft)
  timings.latency.push(elapsed)
  if exact && !samples.is_empty() {
    let intervals = samples.map(observation)
    intervals.sort()
    timings.intervals.push(percentile(intervals, 0.5))
  }
  text(row, "output_token_ids_sha256")
}

///|
fn distribution(values : Array[Double]) -> Json {
  if values.is_empty() {
    return Json::null()
  }
  values.sort()
  {
    "count": values.length(),
    "median": percentile(values, 0.5),
    "p95": percentile(values, 0.95),
  }
}

///|
async fn replay(matrix : Matrix, source : String, raw : String) -> Unit {
  directory(raw)
  workload(source)
  let rows = rows_of(source)
  let summaries = []
  for profile in matrix.profiles {
    let candidates = rows.filter(row => {
      row is { "profile_class": String(kind), .. } &&
      profile.name.has_prefix(kind + "-")
    })
    let history : Map[String, Timings] = Map([])
    for engine in matrix.engines {
      history[engine] = { ttft: [], latency: [], intervals: [], }
    }
    let width = matrix.engines.length()
    for trial in 0..<width {
      let expected = []
      for offset in 0..<width {
        let engine = matrix.engines[(trial + offset) % width]
        let path = raw +
          "/" +
          profile.name +
          "/trial-\{trial+1}-position-\{offset+1}-" +
          engine +
          ".jsonl"
        let data = @utf8.decode(read_document(path))
        guard data.has_suffix("\n") else { fail("incomplete raw trial") }
        let lines = data[:data.length() - 1].split("\n").to_array()
        guard lines.length() == profile.requests else {
          fail("wrong archive trial size")
        }
        for ordinal, line in lines {
          let row = candidates[(trial * profile.requests + ordinal) %
            candidates.length()]
          let digest = verify_row(
            @json.parse(line),
            profile,
            engine,
            trial,
            ordinal,
            selected_case(row, profile.input),
            history[engine],
          )
          if offset == 0 {
            expected.push(digest)
          } else {
            guard expected[ordinal] == digest else {
              fail("greedy output mismatch for " + profile.name)
            }
          }
        }
      }
    }
    for engine in matrix.engines {
      let timings = history[engine]
      let summary : Json = {
        "engine": engine,
        "profile": profile.name,
        "ttft_millis": distribution(timings.ttft),
        "e2e_millis": distribution(timings.latency),
        "inter_token_latency_millis": distribution(timings.intervals),
      }
      summaries.push(summary)
    }
  }
  let report : Json = {
    "schema": "lunaflux.qwen3-archive-review.v1",
    "summary": Json(summaries),
    "greedy_output_agreement": true,
    "speed_comparison_valid": false,
  }
  println(report.stringify())
}
