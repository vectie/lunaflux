///|
/// Import bench5 result directories and the matching request-ordered service
/// log. Reject dropped or extra samples. Never correlate two concurrent clients.
async fn collect(prefix : String, reference : Bool) -> Array[Json] {
  let records = @fs.read_file(prefix + ".log")
    .text()
    .trim()
    .split("\n")
    .to_array()
  let rows = []
  for phase in ["warm", "main", "extra"] {
    for kind in ["64", "brief"] {
      let batch = prefix + phase + kind
      for line in @fs.read_file(batch + ".log").text().split("\n") {
        let fields = line.split(" ").to_array()
        if fields.length() != 3 || fields[2] != "ms" {
          continue
        }
        guard rows.length() < records.length() else {
          fail("incomplete server log")
        }
        let log = records[rows.length()]
        let row = read(batch + "/" + fields[0].to_owned() + ".json")
        guard row is Object(values) &&
          row
          is {
            "task": String(task),
            "seed": Number(seed, ..),
            "variant": String(mode),
            "elapsed_ms": Number(t, ..),
            "usage": {
              "prompt_tokens": Number(p, ..),
              "completion_tokens": Number(n, ..),
              ..
            },
            ..
          } &&
          fields[0] == "\{seed}-\{mode}-\{task}" &&
          fields[1] == t.to_string() else {
          fail("request log mismatch")
        }
        values["ph"] = Json(phase)
        let counters : Map[String, String] = Map([])
        for word in log.split(" ") {
          if word.split("=").to_array() is [key, value] {
            counters[key.to_owned()] = value.to_owned()
          }
        }
        if reference {
          guard counters.get("prompt") == Some(p.to_string()) &&
            counters.get("tokens") == Some(n.to_string()) &&
            @json.parse(counters["ttft"]) is Number(sec, ..) else {
            fail("reference log mismatch")
          }
          values["ttft_ms"] = Json(sec * 1000.0)
          values["rounds"] = @json.parse(counters["rounds"])
        } else {
          guard counters.get("strategy") == Some("mtp") &&
            counters.get("prefill_rows") == Some(p.to_string()) else {
            fail("LF log mismatch")
          }
          for
            key in [
              "attempted", "one", "two", "one_ms", "two_ms", "singles", "prefill_ms",
              "verification_ms", "proposal_ms", "matched", "proposed", "rollbacks",
              "decode_digest", "shard_ms", "wait_ms", "send_ms", "baseline_ms",
            ] {
            guard counters.get(key) is Some(raw) else {
              fail("counter missing " + key)
            }
            values[key] = @json.parse(raw)
          }
        }
        rows.push(row)
      }
    }
  }
  guard rows.length() == records.length() else {
    fail("unmatched server records")
  }
  ignore(score(rows, reference~))
  rows
}
