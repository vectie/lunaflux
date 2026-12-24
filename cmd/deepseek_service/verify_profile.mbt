///|
/// Per-turn workspace. Only counters and elapsed milliseconds are logged.
/// A hit below counts an accepted target row, which can include EOS.
priv struct Verification {
  drafts : @draft.CopyFirstDrafter
  scratch : FixedArray[Int32]
  inputs : FixedArray[Int32]
  committed : FixedArray[Int32]
  counts : FixedArray[Int32]
  hits : FixedArray[Int32]
  ms : FixedArray[UInt64]
  mut last_accepted : Int32
  mut dspark_calls : Int32
  mut dspark_ms : UInt64
  mut copy_calls : Int32
  mut copy_proposals : Int32
  mut copy_hits : Int32
  mut proposals : Int32
}

///|
fn Verification::new() -> Verification {
  {
    drafts: @draft.CopyFirstDrafter::new(),
    scratch: FixedArray::make(5, 0),
    inputs: FixedArray::make(6, 0),
    committed: FixedArray::make(6, 0),
    counts: FixedArray::make(6, 0),
    hits: FixedArray::make(6, 0),
    ms: FixedArray::make(6, 0UL),
    last_accepted: 5,
    dspark_calls: 0,
    dspark_ms: 0UL,
    copy_calls: 0,
    copy_proposals: 0,
    copy_hits: 0,
    proposals: 0,
  }
}

///|
fn Verification::observe(
  self : Self,
  width : Int32,
  n : Int32,
  copied : Bool,
  elapsed : UInt64,
) -> Unit {
  let i = width - 1
  self.counts[i] += 1
  self.hits[i] += n - 1
  self.ms[i] += elapsed
  self.proposals += i
  if copied {
    self.copy_calls += 1
    self.copy_proposals += i
    self.copy_hits += n - 1
  }
}

///|
fn Verification::report(self : Self) -> Unit {
  let b = StringBuilder()
  b.write_string(
    "verify dspark=\{self.dspark_calls} draft_ms=\{self.dspark_ms} copy=\{self.copy_calls} copied=\{self.copy_proposals} copy_hits=\{self.copy_hits}",
  )
  for i in 0..<6 {
    b.write_string(" w\{i+1}=\{self.counts[i]}/\{self.hits[i]}/\{self.ms[i]}")
  }
  println(b.to_string())
}

///|
/// Called only while this lane owns the TP step. A single suffix lookup
/// chooses either copied tokens or a neural draft, never both.
async fn Verification::next(
  self : Self,
  g : GPU,
  t : Tables,
  peer : @socket.Tcp,
  history : Array[Int32],
  text_start : Int32,
  token : Int32,
  left : Int32,
  ready : Array[Int32],
) -> Unit {
  let base = history.length()
  history.push(token)
  let copied = if left > 1 {
    self.drafts.propose(history[text_start:], [], self.scratch)
  } else {
    0
  }
  let after_draft = copied == 0 && left > 1 && base > 0
  let fallback = if after_draft {
    ignore(t.prefetch(history))
    let begin = @env.now()
    let tokens = dspark_draft(
      g,
      peer,
      token,
      base,
      max_width=g.dec.adaptive_dspark_width(self.last_accepted),
    )
    self.dspark_ms += @env.now() - begin
    self.dspark_calls += 1
    tokens
  } else {
    []
  }
  let step = @draft.Flash1214SpeculativeStep::from_proposal(
    token,
    if copied > 0 {
      self.scratch[:copied]
    } else {
      fallback[:]
    },
    self.inputs,
    copied=copied > 0,
    max_block=(left - 1).max(1),
  )
  ignore(history.pop())
  let batch = Array::makei(step.verify_rows, i => self.inputs[i])
  let start = @env.now()
  let picks = verify_rows(g, t, peer, history, batch, true, after_draft~)
  let elapsed = @env.now() - start
  let n = @draft.verify_speculative_batch(
    step,
    batch[:],
    picks[:],
    self.committed,
  )
  self.last_accepted = n - 1
  self.observe(batch.length(), n, step.used_copy_first, elapsed)
  rewind(history, base + n)
  for i in 0..<n {
    ready.push(self.committed[n - i - 1])
  }
}
