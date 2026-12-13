///|
fn divergence(actual : Array[Int32], expected : Array[Int32]) -> Int32? {
  let shared = Int32::min(actual.length(), expected.length())
  for i in 0..<shared {
    if actual[i] != expected[i] {
      return Some(i)
    }
  }
  if actual.length() != expected.length() {
    Some(shared)
  } else {
    None
  }
}

///|
fn token_summary(
  actual : Array[Int32],
  expected : Array[Int32],
) -> Map[String, Json] raise {
  let index = divergence(actual, expected)
  let start = Int32::max(index.unwrap_or(0) - 3, 0)
  let end = Int32::min(start + 8, actual.length())
  let text = actual.map(x => x.to_string()).join(",")
  {
    "first_divergence": match index {
      Some(i) => Json(i)
      None => Json::null()
    },
    "token_count": Json(actual.length()),
    "sha256": Json(sha256(@utf8.encode(text))),
    "divergence_window": Json(actual[start:end].to_owned()),
  }
}

///|
fn token_id(value : Json) -> Int32 raise {
  let id : Int32 = @json.from_json(value)
  guard id >= 0 && id < 151669 else { fail("expected a Qwen3 token ID") }
  id
}

///|
fn stream_tokens(
  payload : String,
  llama~ : Bool = false,
) -> (Array[Int32], Bool) raise {
  let ids = []
  let mut terminal = false
  let mut done = false
  for raw in payload.split("\n") {
    let line = raw.trim()
    if line.is_empty() || line.has_prefix(":") {
      continue
    }
    guard !done && line.has_prefix("data:") else { fail("invalid SSE record") }
    let text = line[5:].trim()
    if text == "[DONE]" {
      guard terminal else { fail("early stream end") }
      done = true
      continue
    }
    guard !terminal else { fail("unexpected data following terminal record") }
    let event = @json.parse(text)
    if llama {
      guard event is Object(fields) && !fields.contains("error") else {
        fail("invalid llama.cpp event")
      }
      if fields.get("content") is Some(fragment) {
        guard fragment is String(_) else { fail("invalid content") }
      }
      if fields.get("tokens") is Some(tokens) {
        guard tokens is Array(raw_ids) else { fail("missing token IDs") }
        for id in raw_ids {
          ids.push(token_id(id))
        }
      }
      if fields.get("stop") is Some(stop) {
        terminal = @json.from_json(stop)
      }
    } else {
      match event {
        {
          "schema": "lunaflux.benchmark-token.v1",
          "token_id": id,
          "text": String(_),
          ..
        } => ids.push(token_id(id))
        { "schema": "lunaflux.benchmark-terminal.v1", "text": String(_), .. } =>
          terminal = true
        _ => fail("invalid LunaFlux token event")
      }
    }
  }
  (ids, terminal && (done || llama))
}

///|
fn percentile(sorted : Array[Double], ratio : Double) -> Double {
  let pos = (sorted.length() - 1).to_double() * ratio
  let lower = pos.to_int()
  let weight = pos - lower.to_double()
  sorted[lower] * (1.0 - weight) +
  sorted[Int32::min(lower + 1, sorted.length() - 1)] * weight
}

///|
async fn invoke(
  url : String,
  body : Bytes,
  timeout : Int32,
) -> (Double, Array[Int32], Bool) {
  let start = @bench.monotonic_clock_start()
  let headers = Map([
    (@http.CaseInsensitiveString("Content-Type"), "application/json"),
    (@http.CaseInsensitiveString("Accept"), "text/event-stream"),
  ])
  let (response, data) = @async.with_timeout(timeout, () => {
    @http.post(url, body, headers~)
  })
  let millis = @bench.monotonic_clock_end(start) / 1000.0
  guard response.code >= 200 && response.code < 300 else {
    fail("benchmark request rejected")
  }
  let (tokens, complete) = stream_tokens(data.text())
  (millis, tokens, complete)
}

///|
async fn quick(
  url : String,
  request : String,
  args : ArrayView[String],
) -> Unit {
  guard url.has_prefix("http://127.0.0.1:") &&
    url.has_suffix("/benchmark/v1/token-ids") &&
    url[17:].split("/").to_array() is [port, "benchmark", "v1", "token-ids"] &&
    !port.is_empty() &&
    port.iter().all(c => c >= '0' && c <= '9') else {
    fail("diagnostic requires a loopback LunaFlux endpoint")
  }
  let mut requests = 40
  let mut concurrency = 1
  let mut warmups = 8
  let mut timeout = 120000
  let mut expected = [92648, 4532]
  let mut learn = false
  let mut i = 0
  while i < args.length() {
    let key = args[i]
    i += 1
    if key == "--learn-expected" {
      learn = true
      continue
    }
    guard i < args.length() else { fail("missing diagnostic option") }
    let value = args[i]
    i += 1
    match key {
      "--requests" => requests = @string.parse_int(value)
      "--concurrency" => concurrency = @string.parse_int(value)
      "--warmups" => warmups = @string.parse_int(value)
      "--timeout" => timeout = (@string.parse_double(value) * 1000.0).to_int()
      "--expected" =>
        expected = value.split(",").to_array().map(s => @string.parse_int(s))
      _ => fail("unknown diagnostic option " + key)
    }
  }
  guard requests >= 1 &&
    requests <= 65536 &&
    concurrency >= 1 &&
    concurrency <= 1024 &&
    warmups >= 0 &&
    warmups <= 65536 &&
    timeout > 0 &&
    timeout <= 3600000 &&
    expected.all(id => id >= 0 && id < 151669) else {
    fail("diagnostic limits exceeded")
  }
  let body = read_document(@fs.realpath(request))
  if learn {
    let (_, ids, ok) = invoke(url, body, timeout)
    guard ok else { fail("incomplete reference request") }
    expected = ids
  }
  for _ in 0..<warmups {
    let (_, ids, ok) = invoke(url, body, timeout)
    guard ok && ids == expected else { fail("warmup mismatch") }
  }
  let jobs : Array[async () -> (Double, Array[Int32], Bool)] = Array::make(
    requests,
    () => invoke(url, body, timeout),
  )
  let start = @bench.monotonic_clock_start()
  let rows = @async.all(jobs[:], max_concurrent=concurrency)
  let seconds = @bench.monotonic_clock_end(start) / 1000000.0
  guard seconds > 0.0 else { fail("invalid clock interval") }
  let mut tokens = 0
  let mut incorrect = 0
  let mut elapsed = 0.0
  let latency = []
  let mismatches = []
  for index, row in rows {
    let (ms, ids, ok) = row
    tokens += ids.length()
    elapsed += ms
    latency.push(ms)
    if !ok || ids != expected {
      incorrect += 1
      if mismatches.length() < 8 {
        let summary = token_summary(ids, expected)
        summary["index"] = Json(index)
        summary["complete"] = Json(ok)
        mismatches.push(summary)
      }
    }
  }
  latency.sort()
  let result : Json = {
    "concurrency": concurrency,
    "requests": requests,
    "output_tokens": tokens,
    "correct_requests": requests - incorrect,
    "incorrect_requests": incorrect,
    "mismatches": Json(mismatches),
    "wall_seconds": seconds,
    "requests_per_second": requests.to_double() / seconds,
    "output_tokens_per_second": tokens.to_double() / seconds,
    "latency_ms": {
      "mean": elapsed / requests.to_double(),
      "min": latency[0],
      "max": latency[requests - 1],
      "p50": percentile(latency, 0.5),
      "p95": percentile(latency, 0.95),
      "p99": percentile(latency, 0.99),
    },
    "expected": Json(token_summary(expected, expected)),
  }
  println(result.stringify())
  guard incorrect == 0 else { fail("diagnostic output mismatch") }
}
