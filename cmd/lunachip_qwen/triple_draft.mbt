///|
/// The caller joins exactly the request issued for this window's prefix P+A+B.
/// The draft returns C, D and (when needed) E. D and E are only proposals.
/// The current window must have committed all three conditioning tokens.
fn next_triple_draft_after_commit(
  emitted : Int32,
  bonus : Int32,
  remaining : Int32,
  stopped : Bool,
  ahead : ArrayView[Int32],
) -> ArrayView[Int32] {
  if emitted != 3 ||
    stopped ||
    remaining < 2 ||
    ahead.length() != remaining.min(3) ||
    ahead[0] != bonus ||
    ahead.iter().any(t => t < 0 || t >= 151936) {
    return ahead[:0]
  }
  ahead[1:]
}

///|
fn draft_token_ids(value : Json) -> Array[Int32] raise {
  guard value is Array(xs) else { fail("expected token array") }
  xs.map(x => {
    guard x is Number(n, ..) &&
      n >= 0 &&
      n < 151936 &&
      n == n.to_int().to_double() else {
      fail("invalid token")
    }
    n.to_int()
  })
}

///|
/// Offline CPU-only diagnostic against previously validated greedy targets.
/// A serial oracle has no logits for rejected paths. Poison those discarded
/// IDs and check the full committed prefix and KV boundary at every step.
async fn triple_draft_proof(targets : String, receipt : String) -> Unit {
  assert_false(@fs.exists(receipt))
  assert_true(@fs.exists(targets + "/PASS"))
  let inputs : Array[(Array[Int32], Array[Int32])] = []
  for i in 0..<6 {
    let path = targets + "/case\{i}"
    guard @json.parse(@fs.read_file(path + "/manifest.json").text())
      is { "prompt_tokens": p, .. } &&
      @json.parse(@fs.read_file(path + "/simulation-result.json").text())
      is {
        "tokens": t,
        "positions": Array(ps),
        "compared_vocabulary": 151936,
        ..
      } else {
      fail("greedy target evidence")
    }
    let prompt = draft_token_ids(p)
    let tokens = draft_token_ids(t)
    assert_eq(prompt.length() + 12, tokens.length())
    assert_eq(tokens[:prompt.length()].to_owned(), prompt)
    for j in (prompt.length() - 1)..<(tokens.length() - 1) {
      guard ps[j]
        is {
          "reference_argmax": Number(a, ..),
          "emulator_argmax": Number(b, ..),
          ..
        } &&
        a == b &&
        a == tokens[j + 1].to_double() else {
        fail("target agreement")
      }
    }
    inputs.push((prompt, tokens))
  }
  let summary : Array[Json] = []
  let records : Array[Json] = []
  // Warm the same service before either mode. Each case erases its own slot.
  let _ = draft_predict(inputs[0].0[:], 2)
  for lookahead in [false, true] {
    let mut windows = 0
    let mut outputs = 0
    let mut positions = 0
    let mut attempts = 0
    let mut hits = 0
    let mut sync_us = 0.0
    let mut startup_us = 0.0
    let mut ahead_us = 0.0
    let mut longest_us = 0.0
    for trial in 0..<3 {
      for i, (prompt, oracle) in inputs {
        let f = @qwen.SpeculativeFrontier::new(prompt[:], 12, 64)
        let reset_start = @bench.monotonic_clock_start()
        ignore(draft_request("/slots/0?action=erase", {}))
        sync_us += @bench.monotonic_clock_end(reset_start)
        let mut cache : ArrayView[Int32] = []
        while !f.done() {
          let p = f.position()
          let candidates = (f.remaining() - 1).min(2)
          let sync_start = @bench.monotonic_clock_start()
          let used = !cache.is_empty()
          let proposals = if used {
            cache.to_owned()
          } else if candidates > 0 {
            draft_predict(f.tokens(), candidates)
          } else {
            []
          }
          let cost = @bench.monotonic_clock_end(sync_start)
          if f.generated() == 0 {
            startup_us += cost
          }
          sync_us += cost
          assert_eq(proposals.length(), candidates)
          let epoch = match proposals {
            [a, b] => f.begin_triple(a, b)
            [a] => f.begin(Some(a))
            [] => f.begin(None)
            _ => fail("invalid width")
          }
          // The draft sees only the committed history and its own proposals.
          // Request the bonus and as many next proposals as can be verified.
          let ask = lookahead && proposals.length() == 2 && f.remaining() >= 5
          let ahead_start = @bench.monotonic_clock_start()
          let ahead = if ask {
            attempts += 1
            draft_predict(
              (f.tokens().to_owned() + proposals)[:],
              (f.remaining() - 3).min(3),
            )
          } else {
            []
          }
          let extra = if ask {
            @bench.monotonic_clock_end(ahead_start)
          } else {
            0.0
          }
          ahead_us += extra
          longest_us = longest_us.max(extra)
          let a = oracle[p + 1]
          let b = if candidates >= 1 && proposals[0] == a {
            oracle[p + 2]
          } else {
            151934
          }
          let c = if candidates == 2 && proposals[0] == a && proposals[1] == b {
            oracle[p + 3]
          } else {
            151935
          }
          let emitted = match proposals {
            [_, _] => f.commit_triple(epoch, a, b, c)
            [_] => f.commit(epoch, a, Some(b))
            _ => f.commit(epoch, a, None)
          }
          assert_eq(f.committed_kv_end(), p + emitted)
          assert_eq(f.tokens().to_owned(), oracle[:p + 1 + emitted].to_owned())
          cache = next_triple_draft_after_commit(
            emitted,
            c,
            f.remaining(),
            f.done(),
            ahead[:],
          )
          if !cache.is_empty() {
            hits += 1
          }
          outputs += emitted
          positions += candidates + 1
          windows += 1
          records.push({
            "lookahead": lookahead,
            "case": i,
            "trial": trial,
            "position": p,
            "proposals": proposals,
            "used": used,
            "emitted": emitted,
            "ahead": ahead,
            "sync_us": cost,
            "extra_us": extra,
            "cached": cache.length(),
          })
        }
        assert_eq(f.tokens().to_owned(), oracle)
      }
    }
    assert_eq(outputs, 216)
    let den = outputs.to_double() * 1000.0
    summary.push({
      "lookahead": lookahead,
      "windows": windows,
      "outputs": outputs,
      "positions": positions,
      "attempts": attempts,
      "hits": hits,
      "synchronous_ms_per_output": sync_us / den,
      "first_request_ms_per_output": startup_us / den,
      "extra_ms_per_output": ahead_us / den,
      "max_extra_request_ms": longest_us / 1000.0,
    })
  }
  let report : Json = {
    "status": "PASS",
    "physical_execution": false,
    "targets": targets,
    "summary": summary,
    "records": records,
    "scope": "CPU service time only. Slot erase and correction included. Both kinds of request ran serially. Extra time is an overlap candidate. No simulated sleep, FPGA execution, logits for rejected suffixes or throughput claim.",
  }
  @fs.write_file(
    receipt,
    report.stringify(indent=2) + "\n",
    create_mode=CreateNew,
  )
  println(Json(summary).stringify())
}
