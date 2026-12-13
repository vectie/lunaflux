///|
/// Diagnostic experiment, not the production scheduler. HTTP, PCIe protocol
/// allocations and CPU cache repair remain inside the measured interval.
#derive(ToJson)
priv struct SpeculativeSample {
  position : Int32
  seed : Int32
  proposal : Int32?
  proposal2 : Int32?
  target0 : Int32
  target1 : Int32?
  target2 : Int32?
  emitted : Int32
  committed_kv_end : Int32
  host_us : Double
  draft_us : Double
  lookahead_request_us : Double
  lookahead_join_us : Double
  used_lookahead : Bool
  target_us : Double
  cycles : SpeculativeCycles
  launches : Array[CycleSnapshot]
}

///|
#derive(ToJson)
priv struct SpeculativeTrial {
  tokens : Array[Int32]
  samples : Array[SpeculativeSample]
  host_us : Double
  prefill_us : Double
  counter_before : Array[UInt32]
  counter_after : Array[UInt32]
  profile_before_request : Int32
  profile_after_request : Int32
  wb_before : Array[UInt32]
  wb_after : Array[UInt32]
}

///|
fn wb_profile_enabled() -> Bool {
  @env.get_env_var("PBLAZE3_LOGITS_OVERLAP") == Some("1") ||
  @env.get_env_var("PBLAZE3_LOGITS_OBSERVE") == Some("1")
}

///|
fn decode_wb_snapshot(words : Bytes) -> Array[UInt32] raise {
  assert_eq(words.length(), 16, msg="WB11 snapshot must contain four words")
  Array::makei(4, i => decode_word(words, i))
}

///|
// Same reset domain as the profiling counters. Sample both ends outside
// both the wall clock and the transport request interval.
async fn Jtag::wb_snapshot(self : Self) -> Array[UInt32] {
  if !wb_profile_enabled() {
    return []
  }
  decode_wb_snapshot(self.read(0x80100304UL, 16))
}

///|
async fn draft_request(path : String, body : Json) -> Json {
  let client = @http.Client("http://127.0.0.1:18991")
  defer client.close()
  let text = body.stringify()
  let status = client.post(path, text, extra_headers={
    "Content-Type": "application/json",
    "Content-Length": @utf8.encode(text).length().to_string(),
  })
  let response = client.read_all().text()
  assert_eq(status.code, 200, msg=response)
  @json.parse(response)
}

///|
async fn draft_predict(
  tokens : ArrayView[Int32],
  count : Int32,
) -> Array[Int32] {
  // No target future token or golden reference is visible to the draft.
  let response = draft_request("/completion", {
    "prompt": tokens.to_owned(),
    "n_predict": count,
    "temperature": 0,
    "seed": 1,
    "return_tokens": true,
    "cache_prompt": true,
    "id_slot": 0,
    "stream": false,
  })
  guard response is { "tokens": Array(values), .. } && values.length() <= count else {
    fail("unexpected draft response")
  }
  values.map(value => {
    guard value is Number(n, ..) &&
      n >= 0 &&
      n < 151936 &&
      n == n.to_int().to_double() else {
      fail("invalid draft token")
    }
    n.to_int()
  })
}

///|
fn next_draft_after_commit(
  proposal : Int32?,
  target0 : Int32,
  target1 : Int32?,
  ahead : ArrayView[Int32],
) -> Int32? {
  match ahead {
    [bonus, next] if proposal == Some(target0) && target1 == Some(bonus) =>
      Some(next)
    _ => None
  }
}

///|
async fn speculative_trial(
  jtag : Jtag,
  source : Source,
  plans : Array[@qwen.DecodeStep],
  pairs : Array[@qwen.DualVectorDecode],
  singles : Array[Array[ResidentProgram]],
  paired : Array[Array[ResidentProgram]],
  triple : TripleRun?,
  prompt : Array[Int32],
  generation : Int32,
  use_draft~ : Bool,
  replay~ : SpeculativeTrial? = None,
  capture_to~ : String? = None,
) -> SpeculativeTrial {
  let initial = cycle_snapshot(decode_hex(jtag.request("S")))
  assert_true(initial.sequence == initial.after && (initial.status & 11U) == 1U)
  let mut sequence = initial.sequence
  let prefill_start = @bench.monotonic_clock_start()
  for p in 0..<(prompt.length() - 1) {
    let plan = plans[p]
    jtag.write(plan.embedding_address(), source.step_input(plan, prompt[p]))
    jtag.set_word(0x80100048UL, plan.logits_address().to_uint())
    let snapshots = jtag.speculative_execute(singles[p], sequence)
    sequence = snapshots.last().unwrap().sequence
    if capture_to is Some(path) {
      @fs.write_file(
        path + "/prefill-p\{p}.bin",
        jtag.read(plan.logits_address(), 607744),
        create_mode=CreateNew,
      )
    }
  }
  let prefill_us = @bench.monotonic_clock_end(prefill_start)
  let frontier = @qwen.SpeculativeFrontier::new(
    prompt[:],
    generation,
    source.layout.context(),
  )
  let samples : Array[SpeculativeSample] = []
  let wb_before = jtag.wb_snapshot()
  let counter_before = jtag.trial_counters(true)
  ignore(jtag.request("S"))
  let profile_before_request = jtag.sequence
  let clock = @bench.monotonic_clock_start()
  let overlap = use_draft &&
    replay is None &&
    @env.get_env_var("PBLAZE3_DRAFT_LOOKAHEAD") == Some("1")
  let mut cached : Array[Int32] = []
  // Include the draft's new-request cache reset as well as later rejection
  // repair; it must not disappear behind the counter-snapshot boundary.
  if use_draft && replay is None {
    ignore(draft_request("/slots/0?action=erase", {}))
  }
  while !frontier.done() {
    let start = @bench.monotonic_clock_start()
    let p = frontier.position()
    let seed = frontier.seed()
    let used_lookahead = !cached.is_empty()
    let (proposal, proposal2) = if replay is Some(previous) {
      guard samples.length() < previous.samples.length() else {
        fail("replay length")
      }
      let expected = previous.samples[samples.length()]
      assert_eq(expected.position, p)
      assert_eq(expected.seed, seed)
      (expected.proposal, expected.proposal2)
    } else if use_draft && frontier.remaining() >= 2 {
      let count = if triple is Some(_) && frontier.remaining() >= 3 {
        2
      } else {
        1
      }
      let proposals = if used_lookahead {
        cached
      } else {
        draft_predict(frontier.tokens(), count)
      }
      match proposals {
        [a, b] if count == 2 => (Some(a), Some(b))
        [a] => (Some(a), None)
        [] if triple is Some(_) => (None, None)
        _ => fail("invalid proposal count")
      }
    } else {
      (None, None)
    }
    let draft_us = @bench.monotonic_clock_end(start)
    let epoch = if proposal2 is Some(b) {
      frontier.begin_triple(proposal.unwrap(), b)
    } else {
      frontier.begin(proposal)
    }
    let target = @bench.monotonic_clock_start()
    let plan = plans[p]
    jtag.write(plan.embedding_address(), source.step_input(plan, seed))
    jtag.set_word(0x80100048UL, plan.logits_address().to_uint())
    if proposal is Some(token) {
      let second = pairs[p].second()
      jtag.write(second.embedding_address(), source.step_input(second, token))
      jtag.set_word(0x801002d4UL, second.logits_address().to_uint())
    }
    let program = if proposal2 is Some(token) {
      let run = triple.unwrap()
      let third = run.plans[p].step(2).unwrap()
      jtag.write(third.embedding_address(), source.step_input(third, token))
      jtag.set_word(0x801002f0UL, third.logits_address().to_uint())
      run.launches[p]
    } else if proposal is Some(_) {
      paired[p]
    } else {
      singles[p]
    }
    let mut ahead : Array[Int32] = []
    let mut lookahead_request_us = 0.0
    let mut lookahead_join_us = 0.0
    let (launches, target0, target1, target2, target_us) = @async.with_task_group(group => {
        let pending = if overlap &&
          frontier.remaining() >= (if proposal2 is Some(_) { 5 } else { 4 }) &&
          proposal is Some(token) {
          let prefix = frontier.tokens().to_owned()
          prefix.push(token)
          if proposal2 is Some(b) {
            prefix.push(b)
          }
          let predictions = if proposal2 is Some(_) {
            (frontier.remaining() - 3).min(3)
          } else {
            2
          }
          Some(
            group.spawn(() => {
              let started = @bench.monotonic_clock_start()
              let predicted = draft_predict(prefix[:], predictions)
              (predicted, @bench.monotonic_clock_end(started))
            }),
          )
        } else {
          None
        }
        let launches = jtag.speculative_execute(program, sequence)
        let t0 = jtag.word(0x8010004cUL).reinterpret_as_int()
        let t1 = if proposal is Some(_) {
          Some(jtag.word(0x801002d8UL).reinterpret_as_int())
        } else {
          None
        }
        let t2 = if proposal2 is Some(_) {
          Some(jtag.word(0x801002f4UL).reinterpret_as_int())
        } else {
          None
        }
        let elapsed = @bench.monotonic_clock_end(target)
        if pending is Some(request) {
          let joined = @bench.monotonic_clock_start()
          let (predictions, work) = request.wait()
          ahead = predictions
          lookahead_request_us = work
          lookahead_join_us = @bench.monotonic_clock_end(joined)
        }
        (launches, t0, t1, t2, elapsed)
      },
    )
    sequence = launches.last().unwrap().sequence
    let emitted = if target2 is Some(t2) {
      frontier.commit_triple(epoch, target0, target1.unwrap(), t2)
    } else {
      frontier.commit(epoch, target0, target1)
    }
    cached = if target2 is Some(t2) {
      next_triple_draft_after_commit(
        emitted,
        t2,
        frontier.remaining(),
        frontier.done(),
        ahead[:],
      ).to_owned()
    } else if triple is None &&
      next_draft_after_commit(proposal, target0, target1, ahead[:])
      is Some(next) {
      [next]
    } else {
      []
    }
    let host_us = @bench.monotonic_clock_end(start)
    let sample : SpeculativeSample = {
      position: p,
      seed,
      proposal,
      proposal2,
      target0,
      target1,
      target2,
      emitted,
      committed_kv_end: frontier.committed_kv_end(),
      host_us,
      draft_us,
      lookahead_request_us,
      lookahead_join_us,
      used_lookahead,
      target_us,
      cycles: speculative_cycles(launches),
      launches,
    }
    if replay is Some(previous) {
      let expected = previous.samples[samples.length()]
      assert_eq(target0, expected.target0)
      assert_eq(target1, expected.target1)
      assert_eq(target2, expected.target2)
      assert_eq(emitted, expected.emitted)
    }
    if capture_to is Some(path) {
      // Untimed qualification replay captures the rejected second row before
      // the next window overwrites it. It is never a throughput sample.
      @fs.write_file(
        path + "/round\{samples.length()}-lane0.bin",
        jtag.read(plan.logits_address(), 607744),
        create_mode=CreateNew,
      )
      if proposal is Some(_) {
        @fs.write_file(
          path + "/round\{samples.length()}-lane1.bin",
          jtag.read(pairs[p].second().logits_address(), 607744),
          create_mode=CreateNew,
        )
      }
      if proposal2 is Some(_) {
        @fs.write_file(
          path + "/round\{samples.length()}-lane2.bin",
          jtag.read(
            triple.unwrap().plans[p].step(2).unwrap().logits_address(),
            607744,
          ),
          create_mode=CreateNew,
        )
      }
    }
    samples.push(sample)
  }
  let host_us = @bench.monotonic_clock_end(clock)
  ignore(jtag.request("S"))
  let profile_after_request = jtag.sequence
  let counter_after = jtag.trial_counters(true)
  let wb_after = jtag.wb_snapshot()
  if replay is Some(previous) {
    assert_eq(samples.length(), previous.samples.length())
    assert_eq(frontier.tokens().to_owned(), previous.tokens)
  }
  {
    tokens: frontier.tokens().to_owned(),
    samples,
    host_us,
    prefill_us,
    counter_before,
    counter_after,
    profile_before_request,
    profile_after_request,
    wb_before,
    wb_after,
  }
}
