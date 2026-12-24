///|
priv struct VerificationPolicy {
  strategy : String
  maximum_rows : Int32
  lookup : @lookup.PromptLookup
  dynamic : Bool
  conditional_depth : Bool
  pooled_depth : Bool
  marginal_depth : Bool
  retain_first : Bool
}

///|
fn verification_policy(value : Json?) -> VerificationPolicy? raise {
  guard value is Some(j) else { return None }
  let strategy = if j is Object(m) && m.contains("method") {
    json_string(j, "method")
  } else {
    "lookup"
  }
  guard strategy == "lookup" || strategy == "mtp" || strategy == "dflash2" else {
    fail("unsupported GLM draft strategy")
  }
  let maximum_rows = json_int(j, "maximum_rows")
  let dynamic = json_optional_bool(j, "dynamic")
  let retain_first = json_optional_bool(j, "retain_first")
  let conditional_depth = json_optional_bool(j, "conditional_depth")
  let pooled_depth = json_optional_bool(j, "pooled_depth")
  let marginal_depth = json_optional_bool(j, "marginal_depth")
  if marginal_depth && !pooled_depth {
    fail("marginal depth needs pooled MTP")
  }
  if pooled_depth && !conditional_depth {
    fail("pooled depth needs conditional MTP")
  }
  if conditional_depth &&
    !(dynamic &&
    retain_first &&
    maximum_rows >= 3 &&
    maximum_rows <= 8 &&
    strategy == "mtp") {
    fail("conditional depth needs adaptive multi-row MTP")
  }
  guard (
      !retain_first ||
      maximum_rows == 2 ||
      (strategy == "mtp" && maximum_rows >= 3 && maximum_rows <= 8) ||
      (strategy == "lookup" && maximum_rows <= 8)
    ) &&
    maximum_rows > 1 &&
    (strategy != "mtp" || maximum_rows <= 8) &&
    (strategy != "dflash2" || maximum_rows <= 8) else {
    fail("verification requires multiple output rows")
  }
  Some({
    strategy,
    maximum_rows,
    dynamic,
    conditional_depth,
    pooled_depth,
    marginal_depth,
    retain_first,
    lookup: @lookup.PromptLookup::new(
      minimum_match=json_int(j, "minimum_match"),
      maximum_match=json_int(j, "maximum_match"),
      lookback_tokens=json_int(j, "lookback_tokens"),
    ),
  })
}

///|
fn ServicePlan::extra_bytes(
  self : ServicePlan,
  stage : @glm.GlmDecoderStage,
  ordinal : Int32,
) -> Int64 {
  if self.execution.verification is Some(policy) {
    stage.verification_bytes() +
    (if ordinal == 0 {
      draft_budget(policy.strategy)
    } else if self.execution.draft_sharded_q4 {
      shard_budget
    } else {
      0L
    })
  } else {
    0L
  }
}

///|
priv struct VerificationSession {
  policy : VerificationPolicy
  history : Array[Int32]
  draft : Array[Int32]
  page_tokens : Int32
  mut id : UInt64
  mut generation : UInt64
  mut end : Int32
  mut width : Int32
  mut baseline_ms : UInt64
  mut single : UInt64
  mut debt_ms : UInt64
  mut attempted : Int32
  mut proposed : Int32
  mut accepted : Int32
  mut rejected : Int32
  mut decode_digest : UInt32
  mut depth : MtpDepth
  mut verification_ms : UInt64
}

///|
fn VerificationSession::new(
  policy : VerificationPolicy,
  context : Int32,
  page_tokens : Int32,
) -> Self {
  {
    policy,
    history: Array::make(context, 0),
    draft: Array::make(policy.maximum_rows - 1, 0),
    page_tokens,
    id: 0UL,
    generation: 0UL,
    end: 0,
    width: if policy.dynamic {
      2
    } else {
      policy.maximum_rows
    },
    baseline_ms: 0UL,
    single: 0UL,
    debt_ms: 0UL,
    attempted: 0,
    proposed: 0,
    accepted: 0,
    rejected: 0,
    decode_digest: 2166136261U,
    depth: MtpDepth::new(),
    verification_ms: 0UL,
  }
}

///|
fn ServicePlan::verifier(self : ServicePlan) -> VerificationSession? {
  self.execution.verification.map(policy => {
    VerificationSession::new(policy, self.context, self.history().geometry().0)
  })
}

///|
/// Only accept history tokens as scheduler-owned inputs. No rejected row,
/// previous request, cached future output, or reference answer enters lookup.
async fn VerificationSession::observe(
  self : Self,
  peer : @socket.Tcp,
  plan : @wire.ValidatedPlanFrame,
  cached : Bool,
  head : ProposalHead?,
) -> ArrayView[Int32] {
  guard plan.prefill_count() + plan.decode_count() == 1 else {
    fail("single-stream verification")
  }
  let decode = plan.decode_count() == 1
  let (id, generation, position) = if decode {
    let r = plan.decode_row(0)
    (
      r.request_id_value(),
      r.request_generation_value(),
      r.sequence_token_position(),
    )
  } else {
    let r = plan.prefill_row(0)
    (
      r.request_id_value(),
      r.request_generation_value(),
      r.sequence_token_start(),
    )
  }
  if !decode && position == 0 {
    self.retire(self.id, self.generation)
    self.id = id
    self.generation = generation
  }
  guard self.id == id &&
    self.generation == generation &&
    position == self.end &&
    plan.token_count() <= self.history.length() - position else {
    fail("uncommitted history position")
  }
  for i in 0..<plan.token_count() {
    self.history[position + i] = plan.token_at(i)
  }
  // Fingerprint committed decode inputs, including verified cache hits,
  // excluding the prompt and all uncommitted proposals.
  if decode {
    self.decode_digest = (
        self.decode_digest ^ plan.token_at(0).reinterpret_as_uint()
      ) *
      16777619U
  }
  self.end += plan.token_count()
  if cached {
    return self.draft[:0]
  }
  if decode && self.policy.adaptive() {
    let cap = self.draft
      .length()
      .min(self.page_tokens - position % self.page_tokens - 1)
      .min(self.history.length() - self.end)
    // Isolate depth selection from changing the source of draft tokens.
    if self.policy.conditional_depth && head is Some(h) {
      let n = h.advance(
        peer,
        self.history,
        position,
        self.draft,
        if self.policy.marginal_depth {
          self.depth.marginal_choice(cap)
        } else if self.policy.pooled_depth {
          self.depth.pooled_choice(cap)
        } else {
          self.depth.next_depth(cap)
        },
      )
      return self.draft[:n.max(0)]
    }
    let copied = self.policy.lookup.copy_continuation(
      self.history[:self.end],
      self.draft,
      limit=cap,
    )
    self.depth.copying = copied > 0
    if head is Some(h) {
      // Even a copy must ingest the preceding committed KV exactly once.
      let n = h.advance(
        peer,
        self.history,
        position,
        self.draft,
        if copied > 0 {
          0
        } else {
          self.depth.choose(cap)
        },
      )
      if copied == 0 && n >= 0 {
        return self.draft[:n]
      }
    }
    return self.draft[:copied]
  }
  let skip = !decode ||
    (self.policy.dynamic && (self.single == 0UL || self.debt_ms > 0UL))
  let limit = (self.width - 1)
    .min(self.page_tokens - position % self.page_tokens - 1)
    .min(self.history.length() - self.end)
  if head is Some(h) {
    let generated = h.advance(
      peer,
      self.history,
      position,
      self.draft,
      if skip {
        0
      } else {
        limit
      },
    )
    if generated >= 0 {
      return self.draft[:generated]
    }
  }
  if skip {
    return self.draft[:0]
  }
  let n = self.policy.lookup.copy_continuation(
    self.history[:self.end],
    self.draft,
    limit~,
  )
  self.draft[:n]
}

///|
/// A rejected window includes the measured restore and replay cost. Recover
/// that time in plain steps before trying again. Widen only when the complete
/// window beats equal work at this request's measured single-step rate.
fn VerificationSession::record(
  self : Self,
  extra : Int32,
  retried : Bool,
  ms : UInt64,
  retained~ : Int32 = 0,
) -> Unit {
  if extra == 0 {
    self.single += 1UL
    self.baseline_ms += ms
    self.debt_ms = if self.debt_ms > ms { self.debt_ms - ms } else { 0UL }
    return
  }
  self.attempted += 1
  self.verification_ms += ms
  self.proposed += extra
  let matched = if retried { retained } else { extra }
  self.accepted += matched
  if retried {
    self.rejected += 1
  }
  if self.policy.adaptive() {
    self.depth.record(extra, matched, ms)
    return
  }
  if !self.policy.dynamic || self.single == 0UL {
    return
  }
  let delivered = matched + 1
  let reference = self.baseline_ms * delivered.to_uint64() / self.single
  if retried || ms >= reference {
    self.width = (self.width - 1).max(2)
    self.debt_ms = if ms > reference {
      ms - reference
    } else {
      self.baseline_ms / self.single
    }
  } else if self.width == delivered {
    self.width = (self.width + 1).min(self.policy.maximum_rows)
  }
}

///|
fn VerificationSession::retire(
  self : Self,
  id : UInt64,
  generation : UInt64,
) -> Unit {
  if id != self.id || generation != self.generation {
    return
  }
  self.id = 0UL
  self.generation = 0UL
  self.end = 0
  self.width = if self.policy.dynamic { 2 } else { self.policy.maximum_rows }
  self.baseline_ms = 0UL
  self.single = 0UL
  self.debt_ms = 0UL
  self.attempted = 0
  self.proposed = 0
  self.accepted = 0
  self.rejected = 0
  self.decode_digest = 2166136261U
  self.depth = MtpDepth::new()
  self.verification_ms = 0UL
}

///|
test "a verified but costly block shrinks, rollback cost delays retry" {
  let p = verification_policy(
    Some({
      "maximum_rows": 4,
      "dynamic": true,
      "minimum_match": 2,
      "maximum_match": 8,
      "lookback_tokens": 512,
    }),
  ).unwrap()
  let s = VerificationSession::new(p, 1024, 16)
  s.record(0, false, 80UL)
  s.record(1, false, 120UL)
  assert_eq(s.width, 3)
  s.record(2, false, 270UL)
  assert_eq(s.width, 2)
  assert_eq(s.debt_ms, 30UL)
  s.record(0, false, 80UL)
  s.record(1, true, 240UL)
  assert_eq(s.debt_ms, 160UL)
  assert_eq(s.accepted, 3)
  assert_eq(s.rejected, 1)
  s.record(3, true, 285UL, retained=2)
  assert_eq(s.accepted, 5)
  assert_eq(s.debt_ms, 45UL)
  s.retire(0UL, 0UL)
  assert_eq(s.proposed, 0)
  assert_eq(s.width, 2)
}

///|
test "native head chains up to seven proposals, flash block never exceeds seven proposals" {
  for (name, rows) in [("mtp", 2), ("mtp", 3), ("mtp", 8), ("dflash2", 8)] {
    let j : Json = {
      "method": Json::string(name),
      "maximum_rows": Json::number(rows.to_double()),
      "minimum_match": 2,
      "maximum_match": 4,
      "lookback_tokens": 128,
    }
    let policy = verification_policy(Some(j)).unwrap()
    assert_eq(policy.maximum_rows, rows)
    assert_true(draft_budget(policy.strategy) > 0L)
  }
  for (name, rows) in [("mtp", 9), ("dflash2", 9), ("unknown", 2)] {
    let j : Json = {
      "method": Json::string(name),
      "maximum_rows": Json::number(rows.to_double()),
      "minimum_match": 2,
      "maximum_match": 4,
      "lookback_tokens": 128,
    }
    try verification_policy(Some(j)) catch {
      _ => ()
    } noraise {
      _ => fail("invalid proposal width")
    }
  }
}

///|
test "paired verification reserves exact two-row graph alongside single decode" {
  let v : Json = {
    "method": "mtp",
    "maximum_rows": 2,
    "minimum_match": 2,
    "maximum_match": 12,
    "lookback_tokens": 4096,
    "retain_first": true,
  }
  let policy = execution_policy({ "verification": v })
  assert_true(policy.paired())
  assert_true(policy.replay(32) is CaptureExactCollectives(2))
  assert_false(execution_policy({}).paired())
  let chained = execution_policy({
    "verification": {
      "method": "mtp",
      "maximum_rows": 3,
      "retain_first": true,
      "lookback_tokens": 4096,
      "minimum_match": 2,
      "maximum_match": 12,
    },
  })
  assert_true(chained.replay(32) is CaptureExactCollectives(3))
  let tail = execution_policy({
    "replay_mtp_tail": true,
    "verification": {
      "method": "mtp",
      "maximum_rows": 3,
      "retain_first": true,
      "lookback_tokens": 4096,
      "minimum_match": 2,
      "maximum_match": 12,
    },
  })
  assert_true(tail.replay(32) is CaptureRangeCollectives(3))
  assert_false(tail.verification.unwrap().dynamic)
  for
    j in [
      { "verification": v, "collective_replay": "exact-capacity" },
      { "verification": v, "recurrent_evaluation": "chunk-triangular-f32" },
      {
        "verification": {
          "maximum_rows": 9,
          "retain_first": true,
          "minimum_match": 2,
          "maximum_match": 12,
          "lookback_tokens": 4096,
        },
      },
    ] {
    try execution_policy(Json::object(j)) catch {
      _ => ()
    } noraise {
      _ => fail("unsafe paired execution")
    }
  }
}
