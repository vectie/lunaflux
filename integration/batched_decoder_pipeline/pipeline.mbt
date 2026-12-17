///|
priv enum State {
  Ready
  Preparing
  Dispatching
  Executing
  Committing
  RollingBack
  Delivering
  Releasing
  Failed
  Closed
}

///|
/// Whole-step TP owner. Both ranks receive the same immutable canonical plan;
/// model collectives are already bound in their executors. This owner publishes
/// only after both executions and the remote commit receipt retire.
pub struct BatchedTensorPipeline {
  priv frame : @frame.BatchedDecoderFrame
  priv local_value : @rank.BatchedDecoderRank
  priv remote : @control.DecoderStageClient
  priv local_completion : @wire.CompletionFrameBuffer
  priv samples : Array[Int32]
  priv draft : Array[Int32]
  priv snapshot : @control.StageStateTransaction?
  priv tail : VerifiedTail
  priv mut extra : Int32
  priv mut saved : Bool
  priv mut rejected : Bool
  priv timeout : UInt64
  priv mut epoch : UInt64
  priv mut last_tick : UInt64
  priv mut deadline : UInt64
  priv mut local_ready : Bool
  priv mut remote_ready : Bool
  priv mut failed : Bool
  priv mut busy : Bool
  priv mut release_id : UInt64
  priv mut release_generation : UInt64
  priv mut state : State
}

///|
pub fn BatchedTensorPipeline::new(
  frame : @frame.BatchedDecoderFrame,
  local_value : @rank.BatchedDecoderRank,
  remote : @control.DecoderStageClient,
  limits : @protocol.WorkerProtocolLimits,
  inference_limits : @inference.InferenceLimits,
  timeout_millis~ : UInt64 = 300000UL,
  snapshot? : @control.StageStateTransaction,
) -> Self raise {
  guard !local_value.outputs_token() &&
    remote.outputs_token() &&
    remote.is_batched() &&
    frame.geometry() == local_value.geometry() &&
    remote.output_capacity() >= frame.geometry().1 &&
    timeout_millis > 0UL &&
    timeout_millis <= 300000UL else {
    raise @frame.BatchFrameError::InvalidCapacity
  }
  {
    frame,
    local_value,
    remote,
    local_completion: @wire.CompletionFrameBuffer::new(limits, inference_limits),
    samples: Array::make(frame.geometry().1, 0),
    draft: Array::make(frame.geometry().1, 0),
    snapshot,
    tail: VerifiedTail::new(frame.page_rows()),
    extra: 0,
    saved: false,
    rejected: false,
    timeout: timeout_millis,
    epoch: 0UL,
    last_tick: 0UL,
    deadline: 0UL,
    local_ready: false,
    remote_ready: false,
    failed: false,
    busy: false,
    release_id: 0UL,
    release_generation: 0UL,
    state: Ready,
  }
}

///|
pub fn BatchedTensorPipeline::begin(
  self : Self,
  plan : @wire.ValidatedPlanFrame,
  writer : @wire.CompletionFrameWriter,
  epoch~ : UInt64,
  local_now_millis~ : UInt64,
  draft~ : ArrayView[Int32] = [],
) -> Unit raise {
  guard !self.busy &&
    self.state is Ready &&
    epoch > self.epoch &&
    local_now_millis >= self.last_tick &&
    local_now_millis <= 0xffffffffffffffffUL - self.timeout else {
    raise @frame.BatchFrameError::Busy
  }
  guard draft.length() < self.samples.length() &&
    (
      draft.is_empty() ||
      (
        self.snapshot is Some(t) &&
        t.supports(draft.length()) &&
        self.tail.remaining == 0 &&
        epoch <= 0xffffffffffffffffUL - draft.length().to_uint64() &&
        plan.decode_count() == 1 &&
        plan.prefill_count() == 0
      )
    ) else {
    raise @frame.BatchFrameError::InvalidCapacity
  }
  self.frame.stage(plan, writer)
  self.state = Failed
  self.extra = draft.length()
  self.rejected = false
  self.saved = false
  if self.tail.remaining > 0 {
    self.tail.deliver(plan, self.samples)
    self.state = Delivering
    self.epoch = epoch
    self.last_tick = local_now_millis
    self.deadline = local_now_millis + self.timeout
    return
  }
  for i, token in draft {
    self.draft[i] = token
  }
  self.local_value.begin(plan, self.local_completion.writer_for(plan), draft~)
  self.remote.prepare(
    plan,
    epoch~,
    local_now_millis~,
    tentative=self.extra > 0,
    draft~,
  )
  if self.extra > 0 && self.snapshot is Some(snapshot) {
    snapshot.save()
  }
  self.epoch = epoch
  self.last_tick = local_now_millis
  self.deadline = local_now_millis + self.timeout
  self.local_ready = false
  self.remote_ready = false
  self.state = Preparing
}

///|
pub async fn BatchedTensorPipeline::progress(
  self : Self,
  local_now_millis~ : UInt64,
) -> Bool {
  guard !self.busy &&
    self.state
    is (Preparing
    | Dispatching
    | Executing
    | Committing
    | Releasing
    | RollingBack
    | Delivering) else {
    raise @frame.BatchFrameError::Busy
  }
  self.busy = true
  defer {
    self.busy = false
  }
  errdefer {
    self.state = Failed
  }
  guard local_now_millis >= self.last_tick && local_now_millis < self.deadline else {
    raise @control.StageControlError::Failed
  }
  self.last_tick = local_now_millis
  match self.state {
    Delivering => {
      ignore(self.frame.complete(self.samples[:1], execution_failed=false))
      self.state = Ready
      true
    }
    Preparing => {
      if self.extra > 0 && !self.saved && self.snapshot is Some(snapshot) {
        self.saved = snapshot.saved()
        if !self.saved {
          return false
        }
      }
      if !self.local_ready {
        self.local_ready = self.local_value.inputs_ready()
      }
      if !self.remote_ready {
        self.remote_ready = self.remote.poll(local_now_millis~)
      }
      if self.local_ready && self.remote_ready {
        self.remote.run(local_now_millis~)
        self.local_ready = false
        self.remote_ready = false
        self.state = Dispatching
        // A long local graph enqueue must not delay the peer's run command.
        // Only the bounded send retires here; neither rank may publish yet.
        if self.remote.dispatch_run(local_now_millis~) {
          self.local_value.submit()
          self.state = Executing
        }
      }
      false
    }
    Dispatching => {
      if self.remote.dispatch_run(local_now_millis~) {
        self.local_value.submit()
        self.state = Executing
      }
      false
    }
    Executing => {
      if !self.local_ready {
        self.local_ready = self.local_value.progress()
      }
      if !self.remote_ready {
        self.remote_ready = self.remote.poll(local_now_millis~)
      }
      if self.local_ready && self.remote_ready {
        self.failed = self.local_value.execution_failed() ||
          self.remote.execution_failed()
        if !self.failed {
          guard self.remote.output_rows() ==
            self.frame.output_rows() + self.extra else {
            raise @control.StageControlError::InvalidMessage
          }
          for row in 0..<(self.frame.output_rows() + self.extra) {
            self.samples[row] = self.remote.sampled_token_at(row)
          }
          for i in 0..<self.extra {
            if self.samples[i] != self.draft[i] {
              let snapshot = self.snapshot.unwrap()
              let retained = if snapshot.retains_first() { i + 1 } else { 0 }
              self.remote.rollback(local_now_millis~, retained~)
              snapshot.restore(retained~)
              // Rebuild only the longest matching prefix. A smaller shape
              // may round differently, so verify again before caching it.
              // Every retry strictly reduces the physical row count.
              self.extra = i
              self.local_ready = false
              self.remote_ready = false
              self.state = RollingBack
              return false
            }
          }
        }
        self.remote.commit(pipeline_failed=self.failed, local_now_millis~)
        self.state = Committing
      }
      false
    }
    RollingBack => {
      if !self.local_ready {
        self.local_ready = self.snapshot.unwrap().restored()
      }
      if !self.remote_ready {
        self.remote_ready = self.remote.poll(local_now_millis~)
      }
      if self.local_ready && self.remote_ready {
        let retain_first = self.snapshot.unwrap().retains_first()
        self.local_value.discard_verification(
          retained=if retain_first { self.extra + 1 } else { 0 },
        )
        self.rejected = true
        if retain_first {
          // Deliver the matched proposals and the corrective target sample.
          if self.extra > 0 {
            self.tail.bind(self.frame.sampling_plan(), self.extra)
          }
          self.state = Delivering
          return false
        }
        self.epoch += 1UL
        let plan = self.frame.sampling_plan()
        let draft = self.draft[:self.extra]
        self.local_value.begin(
          plan,
          self.local_completion.writer_for(plan),
          draft~,
        )
        self.remote.prepare(
          plan,
          epoch=self.epoch,
          local_now_millis~,
          tentative=self.extra > 0,
          draft~,
        )
        self.saved = false
        if self.extra > 0 {
          self.snapshot.unwrap().save()
        }
        self.local_ready = false
        self.remote_ready = false
        self.state = Preparing
      }
      false
    }
    Committing => {
      if !self.remote.poll(local_now_millis~) {
        return false
      }
      self.local_value.commit(pipeline_failed=self.failed)
      if self.extra > 0 {
        self.snapshot.unwrap().keep()
        if !self.failed {
          self.tail.bind(self.frame.sampling_plan(), self.extra)
        }
      }
      ignore(
        self.frame.complete(
          self.samples[:self.frame.output_rows()],
          execution_failed=self.failed,
        ),
      )
      self.state = if self.failed { Failed } else { Ready }
      true
    }
    Releasing => {
      if !self.remote.poll(local_now_millis~) {
        return false
      }
      self.local_value.retire_request(self.release_id, self.release_generation)
      self.frame.retire_request(self.release_id, self.release_generation)
      if self.tail.id == self.release_id &&
        self.tail.generation == self.release_generation {
        self.tail.remaining = 0
      }
      self.state = Ready
      true
    }
    _ => raise @frame.BatchFrameError::Busy
  }
}

///|
pub fn BatchedTensorPipeline::pending_verified(self : Self) -> Int32 {
  self.tail.remaining
}

///|
pub fn BatchedTensorPipeline::retried(self : Self) -> Bool {
  self.rejected
}

///|
pub fn BatchedTensorPipeline::completion(
  self : Self,
) -> @wire.ValidatedCompletionFrame raise {
  guard !self.busy && self.state is (Ready | Failed) else {
    raise @frame.BatchFrameError::Busy
  }
  self.frame.completion()
}

///|
/// The scheduler first retires the in-flight batch (discarding cancelled
/// responses), then releases each cancelled/completed request. No cancellation
/// resets another request's KV or recurrent state and none is a device rollback.
pub fn BatchedTensorPipeline::release_request(
  self : Self,
  request_id : UInt64,
  generation : UInt64,
  local_now_millis~ : UInt64,
) -> Unit raise {
  guard !self.busy &&
    self.state is Ready &&
    local_now_millis >= self.last_tick &&
    local_now_millis <= 0xffffffffffffffffUL - self.timeout else {
    raise @frame.BatchFrameError::Busy
  }
  // Validate identity before either rank changes its retained ownership.
  ignore(self.frame.contains_request(request_id, generation))
  self.state = Failed
  self.remote.release_one(request_id, generation, local_now_millis~)
  self.release_id = request_id
  self.release_generation = generation
  self.last_tick = local_now_millis
  self.deadline = local_now_millis + self.timeout
  self.state = Releasing
}

///|
pub fn BatchedTensorPipeline::close(self : Self) -> Unit raise {
  guard !self.busy else { raise @frame.BatchFrameError::Busy }
  if self.state is Closed {
    return
  }
  self.state = Failed
  self.remote.close()
  self.local_value.close()
  self.frame.close()
  self.state = Closed
}
