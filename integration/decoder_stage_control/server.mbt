///|
priv enum ServerPhase {
  Idle
  Released
  Prepared
  Retired
  Poisoned
}

///|
priv enum ServerState {
  Receiving
  Uploading
  Saving
  WaitingActivation
  Executing
  CommittedEffect
  Predicting
  Restoring
  Sending
  Terminal
  FailedState
  Closed
}

///|
/// Plain control transport for one prepared rank. Activation DMA is polled by
/// its own owner; ready_to_submit cannot report true until that owner retires.
/// The server owns the connection but borrows the rank. Close transport/edges
/// before closing rank resources. Cancellation never implies successful commit.
pub struct DecoderStageServer {
  priv rank : StageRank
  priv channel : @channel.RemoteChannel
  priv message : FixedArray[Byte]
  priv plan_bytes : FixedArray[Byte]
  priv candidates : Array[Int32]
  priv plan : @wire.PlanFrameBuffer
  priv completion : @wire.CompletionFrameBuffer
  priv ready_to_submit : () -> Bool raise
  priv arm_activation : (UInt64, Int32, UInt64) -> Unit raise
  priv committed_effect : ((Bool) -> Unit raise)?
  priv poll_committed_effect : () -> Bool raise
  priv state_transaction : StageStateTransaction?
  priv draft_execution : StageDraftExecution?
  priv maximum_token : Int32
  priv timeout_millis : UInt64
  priv mut last_tick : UInt64
  priv mut phase_deadline : UInt64
  priv mut epoch : UInt64
  priv mut phase : ServerPhase
  priv mut state : ServerState
  priv mut busy : Bool
  priv mut decode_step : Bool
  priv mut tentative : Bool
}

///|
pub fn DecoderStageServer::new(
  rank : @rank.SerialDecoderRank,
  connection : @socket.Tcp,
  limits : @protocol.WorkerProtocolLimits,
  inference_limits : @inference.InferenceLimits,
  maximum_buffer_bytes~ : Int64,
  timeout_millis~ : UInt64,
  local_now_millis~ : UInt64,
  ready_to_submit~ : () -> Bool raise,
  arm_activation~ : (UInt64, Int32, UInt64) -> Unit raise = (_, _, _) => (),
  committed_effect? : (Bool) -> Unit raise,
  poll_committed_effect~ : () -> Bool raise = () => true,
  state_transaction? : StageStateTransaction,
  draft_execution? : StageDraftExecution,
) -> Self raise {
  prepare_server(
    Serial(rank),
    connection,
    limits,
    inference_limits,
    maximum_buffer_bytes~,
    timeout_millis~,
    local_now_millis~,
    ready_to_submit~,
    arm_activation~,
    committed_effect?,
    poll_committed_effect~,
    state_transaction?,
    draft_execution?,
  )
}

///|
pub fn DecoderStageServer::new_batched(
  rank : @batch_rank.BatchedDecoderRank,
  connection : @socket.Tcp,
  limits : @protocol.WorkerProtocolLimits,
  inference_limits : @inference.InferenceLimits,
  maximum_buffer_bytes~ : Int64,
  timeout_millis~ : UInt64,
  local_now_millis~ : UInt64,
  state_transaction? : StageStateTransaction,
) -> Self raise {
  prepare_server(
    Batched(rank),
    connection,
    limits,
    inference_limits,
    maximum_buffer_bytes~,
    timeout_millis~,
    local_now_millis~,
    ready_to_submit=() => true,
    state_transaction?,
  )
}

///|
fn prepare_server(
  rank : StageRank,
  connection : @socket.Tcp,
  limits : @protocol.WorkerProtocolLimits,
  inference_limits : @inference.InferenceLimits,
  maximum_buffer_bytes~ : Int64,
  timeout_millis~ : UInt64,
  local_now_millis~ : UInt64,
  ready_to_submit~ : () -> Bool raise,
  arm_activation~ : (UInt64, Int32, UInt64) -> Unit raise = (_, _, _) => (),
  committed_effect? : (Bool) -> Unit raise,
  poll_committed_effect~ : () -> Bool raise = () => true,
  state_transaction? : StageStateTransaction,
  draft_execution? : StageDraftExecution,
) -> DecoderStageServer raise {
  guard maximum_buffer_bytes >= required_buffer_bytes(limits) &&
    timeout_millis > 0UL &&
    timeout_millis <= 300000UL &&
    local_now_millis <= 0xffffffffffffffffUL - timeout_millis else {
    raise StageControlError::InvalidConfiguration
  }
  let plan_capacity = @wire.plan_frame_byte_capacity(limits)
  if draft_execution is Some(drafts) {
    guard drafts.capacity <= limits.max_plan_tokens() else {
      raise StageControlError::InvalidConfiguration
    }
  }
  let plan = @wire.PlanFrameBuffer::new(limits, inference_limits)
  let completion = @wire.CompletionFrameBuffer::new(limits, inference_limits)
  let message = FixedArray::make(plan_capacity + control_header_bytes, b'\x00')
  let plan_bytes = FixedArray::make(plan_capacity, b'\x00')
  let channel = @channel.RemoteChannel::new(
    connection,
    max_frame_bytes=message.length(),
    timeout_millis~,
  )
  channel.begin_receive(local_now_millis, idle=true)
  {
    rank,
    channel,
    message,
    plan_bytes,
    candidates: Array::make(
      if rank is Batched(_) && state_transaction is Some(_) {
        limits.max_plan_rows()
      } else {
        0
      },
      0,
    ),
    plan,
    completion,
    ready_to_submit,
    arm_activation,
    committed_effect,
    poll_committed_effect,
    state_transaction,
    draft_execution,
    maximum_token: limits.max_token_id(),
    timeout_millis,
    last_tick: local_now_millis,
    phase_deadline: local_now_millis + timeout_millis,
    epoch: 0UL,
    phase: Idle,
    state: Receiving,
    busy: false,
    decode_step: false,
    tentative: false,
  }
}

///|
fn DecoderStageServer::reply(
  self : Self,
  kind : Int32,
  flags : Int32,
  token : Int32,
  now : UInt64,
) -> Unit raise {
  header(self.message, kind, self.epoch, flags, token)
  self.channel.begin_send(self.message, control_header_bytes, now)
  self.state = Sending
}

///|
fn DecoderStageServer::command(
  self : Self,
  length : Int32,
  now : UInt64,
) -> Unit raise {
  validate_header(self.message, length)
  let kind = read_i32(self.message, 0)
  let flags = read_i32(self.message, 4)
  let epoch = read_u64(self.message, 8)
  let seed = read_i32(self.message, 16)
  let verify = kind == prepare_kind &&
    flags == 2 &&
    self.rank is Batched(_) &&
    seed > 0 &&
    seed < self.candidates.length() &&
    seed <= (length - control_header_bytes) / 4
  guard seed == 0 || (kind == predict_kind && flags == 1) || verify else {
    raise StageControlError::InvalidMessage
  }
  if kind == prepare_kind {
    guard self.phase is (Idle | Released) &&
      (
        flags == 0 ||
        (
          (verify || (flags == 1 && self.rank is Serial(_))) &&
          self.state_transaction is Some(_)
        )
      ) &&
      epoch > self.epoch &&
      length > control_header_bytes else {
      raise StageControlError::InvalidMessage
    }
    let bytes = length - control_header_bytes - 4 * seed
    guard bytes > 0 && bytes <= self.plan_bytes.length() else {
      raise StageControlError::InvalidMessage
    }
    for i in 0..<bytes {
      self.plan_bytes[i] = self.message[control_header_bytes + i]
    }
    let plan = self.plan.load(self.plan_bytes, bytes)
    self.decode_step = plan.decode_count() > 0
    self.tentative = flags != 0
    let writer = self.completion.writer_for(plan)
    if verify && self.rank is Batched(rank) {
      if self.state_transaction is Some(t) && t.retains_first() && seed != 1 {
        raise StageControlError::InvalidMessage
      }
      for i in 0..<seed {
        self.candidates[i] = read_i32(
          self.message,
          control_header_bytes + bytes + i * 4,
        )
      }
      rank.begin(plan, writer, draft=self.candidates[:seed])
    } else {
      self.rank.begin(plan, writer)
    }
    self.epoch = epoch
    self.phase_deadline = now + self.timeout_millis
    self.state = Uploading
    return
  }
  if kind == release_one_kind &&
    flags == 0 &&
    self.phase is (Idle | Released) &&
    length == control_header_bytes + 16 &&
    epoch == self.epoch {
    self.rank.release_one(
      read_u64(self.message, control_header_bytes),
      read_u64(self.message, control_header_bytes + 8),
    )
    self.phase = Released
    self.reply(released_kind, 0, 0, now)
    return
  }
  guard length == control_header_bytes && epoch == self.epoch && epoch > 0UL else {
    raise StageControlError::InvalidMessage
  }
  if kind == predict_kind &&
    (flags == 0 || flags == 1) &&
    self.phase is Idle &&
    self.draft_execution is Some(drafts) {
    if flags == 1 {
      guard seed >= 0 &&
        seed <= self.maximum_token &&
        drafts.begin_seeded is Some(begin) else {
        raise StageControlError::InvalidMessage
      }
      begin(seed)
    } else {
      (drafts.begin)()
    }
    self.phase_deadline = now + self.timeout_millis
    self.state = Predicting
  } else if kind == run_kind && flags == 0 && self.phase is Prepared {
    self.phase_deadline = now + self.timeout_millis
    self.state = WaitingActivation
  } else if kind == commit_kind &&
    (flags == 0 || flags == 1) &&
    self.phase is Retired {
    let failed = flags == 1 || self.rank.execution_failed()
    self.rank.commit(pipeline_failed=failed)
    if self.tentative && self.state_transaction is Some(transaction) {
      // A failed rank is permanently poisoned. Discard its backup only after
      // retirement so teardown can release leases; this does not publish or
      // validate the failed mutations, and no prediction side effect runs.
      (transaction.commit)()
      self.tentative = false
    }
    self.phase = if failed { Poisoned } else { Idle }
    if !failed && self.committed_effect is Some(begin_effect) {
      begin_effect(self.decode_step)
      self.phase_deadline = now + self.timeout_millis
      self.state = CommittedEffect
    } else {
      self.reply(committed_kind, if failed { 1 } else { 0 }, 0, now)
    }
  } else if kind == rollback_kind &&
    self.phase is Retired &&
    self.tentative &&
    !self.rank.execution_failed() &&
    self.state_transaction is Some(transaction) {
    guard flags == (if transaction.retains_first() { 1 } else { 0 }) else {
      raise StageControlError::InvalidMessage
    }
    (transaction.begin_restore)()
    self.phase_deadline = now + self.timeout_millis
    self.state = Restoring
  } else if kind == release_kind && flags == 0 && self.phase is Idle {
    self.rank.release_request()
    self.phase = Released
    self.reply(released_kind, 0, 0, now)
  } else {
    raise StageControlError::InvalidMessage
  }
}

///|
/// One bounded transport or rank phase. The activation owner remains separate;
/// waiting for it never submits early or blocks this cooperative event loop.
pub async fn DecoderStageServer::poll(
  self : Self,
  local_now_millis~ : UInt64,
) -> Unit {
  guard !self.busy else { raise StageControlError::InvalidState }
  guard !(self.state is (FailedState | Closed)) else {
    raise StageControlError::Failed
  }
  self.busy = true
  defer {
    self.busy = false
  }
  errdefer {
    self.state = FailedState
  }
  guard local_now_millis >= self.last_tick &&
    local_now_millis <= 0xffffffffffffffffUL - self.timeout_millis else {
    raise @channel.RemoteChannelError::ClockRegressed
  }
  self.last_tick = local_now_millis
  if self.state
    is (Uploading
    | Saving
    | WaitingActivation
    | Executing
    | CommittedEffect
    | Predicting
    | Restoring) &&
    local_now_millis >= self.phase_deadline {
    raise @channel.RemoteChannelError::TimedOut
  }
  match self.state {
    Receiving =>
      match
        self.channel.poll_receive(
          self.message,
          local_now_millis,
          allow_idle_eof=self.phase is Released,
        ) {
        Some(length) => self.command(length, local_now_millis)
        None => if !self.channel.is_open() { self.state = Terminal }
      }
    Uploading =>
      if self.rank.inputs_ready() {
        if self.tentative && self.state_transaction is Some(transaction) {
          (transaction.begin_save)()
          self.state = Saving
        } else {
          self.inputs_receipt(local_now_millis)
        }
      }
    Saving =>
      if self.state_transaction is Some(transaction) &&
        (transaction.poll_save)() {
        self.inputs_receipt(local_now_millis)
      }
    WaitingActivation =>
      if (self.ready_to_submit)() {
        self.rank.submit()
        self.state = Executing
      }
    Executing =>
      if self.rank.progress() {
        let failed = self.rank.execution_failed()
        let output = !failed && self.rank.produces_token()
        self.phase = Retired
        let rows = if output { self.rank.output_rows() } else { 0 }
        if rows > 1 {
          guard rows <= (self.message.length() - control_header_bytes) / 4 else {
            raise StageControlError::InvalidMessage
          }
          header(self.message, result_kind, self.epoch, 4, rows)
          for row in 0..<rows {
            write_i32(
              self.message,
              control_header_bytes + row * 4,
              self.rank.sampled_token_at(row),
            )
          }
          self.channel.begin_send(
            self.message,
            control_header_bytes + rows * 4,
            local_now_millis,
          )
          self.state = Sending
        } else {
          self.reply(
            result_kind,
            (if failed { 1 } else { 0 }) | (if output { 2 } else { 0 }),
            if output {
              self.rank.sampled_token()
            } else {
              0
            },
            local_now_millis,
          )
        }
      }
    CommittedEffect =>
      if (self.poll_committed_effect)() {
        self.reply(committed_kind, 0, 0, local_now_millis)
      }
    Predicting =>
      if self.draft_execution is Some(drafts) && (drafts.poll)() {
        let count = (drafts.count)()
        guard count > 0 &&
          count <= drafts.capacity &&
          count <= (self.message.length() - control_header_bytes) / 4 else {
          raise StageControlError::InvalidMessage
        }
        header(self.message, drafts_kind, self.epoch, 0, count)
        for row in 0..<count {
          let token = (drafts.token_at)(row)
          guard token >= 0 && token <= self.maximum_token else {
            raise StageControlError::InvalidMessage
          }
          write_i32(self.message, control_header_bytes + row * 4, token)
        }
        self.channel.begin_send(
          self.message,
          control_header_bytes + count * 4,
          local_now_millis,
        )
        self.state = Sending
      }
    Restoring =>
      if self.state_transaction is Some(transaction) &&
        (transaction.poll_restore)() {
        self.rank.rollback_retired(transaction.retains_first())
        self.tentative = false
        self.phase = Idle
        self.reply(rolled_back_kind, 0, 0, local_now_millis)
      }
    Sending =>
      if self.channel.poll_send(local_now_millis) {
        if self.phase is Poisoned {
          self.state = Terminal
        } else {
          self.channel.begin_receive(
            local_now_millis,
            idle=self.phase is (Idle | Released),
          )
          self.state = Receiving
        }
      }
    Terminal => ()
    _ => raise StageControlError::Failed
  }
}

///|
fn DecoderStageServer::inputs_receipt(self : Self, now : UInt64) -> Unit raise {
  (self.arm_activation)(self.epoch, self.rank.live_rows(), now)
  self.phase = Prepared
  self.reply(inputs_kind, 0, 0, now)
}

///|
pub fn DecoderStageServer::is_terminal(self : Self) -> Bool {
  self.state is (Terminal | FailedState | Closed)
}

///|
pub fn DecoderStageServer::close(self : Self) -> Unit raise {
  guard !self.busy else { raise StageControlError::InvalidState }
  self.channel.close()
  self.state = Closed
}
