///|
pub fn BatchedDeviceSampler::begin(self : Self) -> Unit raise {
  guard self.state is Prepared else {
    raise @device.DeviceError::Busy(OrderedExecutorEnqueue)
  }
  self.state = AwaitingInput
}

///|
pub fn BatchedDeviceSampler::poll(self : Self) -> Bool raise {
  match self.state {
    AwaitingInput => {
      self.state = Failed
      if !self.upload.poll(0) {
        self.state = AwaitingInput
        return false
      }
      self.upload.reset(0)
      if self.count == 0 {
        self.state = Retired
        return true
      }
      // Always run the 1-kernel fast path (greedy + shared-memory top-p/top-k) first.
      // Only fall back to the full bitonic sort graph if any row signals status -2.
      self.greedy_executor.launch_captured()
      self.greedy_executor.record_completion()
      self.state = Executing
      false
    }
    Executing => {
      self.state = Failed
      if !self.greedy_executor.poll_completion() {
        self.state = Executing
        return false
      }
      self.greedy_executor.reset()
      self.download.enqueue(
        lane=0,
        host_offset=0L,
        device_offset=0L,
        bytes=self.count.to_int64() * 8L,
        to_device=false,
      )
      self.download.record(0)
      self.state = Downloading
      false
    }
    Downloading => {
      self.state = Failed
      if !self.download.poll(0) {
        self.state = Downloading
        return false
      }
      self.download.read_host(
        self.output,
        host_offset=0L,
        destination_offset=0,
        bytes=self.count * 8,
      )
      self.download.reset(0)
      let mut needs_fallback = false
      for row in 0..<self.count {
        if get_i32(self.output, row * 8 + 4) == -2 {
          needs_fallback = true
          break
        }
      }
      if needs_fallback {
        self.executor.launch_captured()
        self.executor.record_completion()
        self.state = ExecutingFallback
        false
      } else {
        self.state = Retired
        true
      }
    }
    ExecutingFallback => {
      self.state = Failed
      if !self.executor.poll_completion() {
        self.state = ExecutingFallback
        return false
      }
      self.executor.reset()
      self.download.enqueue(
        lane=0,
        host_offset=0L,
        device_offset=0L,
        bytes=self.count.to_int64() * 8L,
        to_device=false,
      )
      self.download.record(0)
      self.state = DownloadingFallback
      false
    }
    DownloadingFallback => {
      self.state = Failed
      if !self.download.poll(0) {
        self.state = DownloadingFallback
        return false
      }
      self.download.read_host(
        self.output,
        host_offset=0L,
        destination_offset=0,
        bytes=self.count * 8,
      )
      self.download.reset(0)
      self.state = Retired
      true
    }
    Retired => true
    _ => raise @device.DeviceError::Busy(OrderedExecutorPoll)
  }
}

///|
pub fn BatchedDeviceSampler::binding(
  self : Self,
) -> @rank.BatchedSampling raise {
  let (vocabulary, _, rows) = self.program.geometry()
  @rank.BatchedSampling::new(
    maximum_outputs=rows,
    vocabulary_size=vocabulary,
    prepare=plan => self.prepare(plan),
    verify=(plan, rows) => self.prepare(plan, verification_rows=rows),
    begin=() => self.begin(),
    poll=() => self.poll(),
    token_at=row => self.token_at(row),
    close=() => self.close(),
  )
}

///|
pub fn BatchedDeviceSampler::token_at(self : Self, row : Int32) -> Int32 raise {
  guard self.state is Retired && row >= 0 && row < self.count else {
    raise @device.DeviceError::Busy(DeviceCopyCreate)
  }
  if get_i32(self.output, row * 8 + 4) == -1 {
    get_i32(self.output, row * 8)
  } else {
    -1
  }
}

///|
pub fn BatchedDeviceSampler::close(self : Self) -> Unit raise {
  if self.state is Closed {
    return
  }
  self.state = Failed
  // Advance only after a release succeeds. A retry must not abort an executor
  // already closed before a later allocation/module cleanup failure.
  while self.close_phase < 14 {
    match self.close_phase {
      0 => self.upload.drain(0)
      1 => self.greedy_executor.abort()
      2 => self.executor.abort()
      3 => self.download.drain(0)
      4 => self.greedy_executor.close()
      5 => self.executor.close()
      6 => self.download.close()
      7 => self.upload.close()
      8 =>
        while !self.functions.is_empty() {
          self.functions[self.functions.length() - 1].close()
          ignore(self.functions.pop())
        }
      9 => self.stream.close()
      10 => self.results.close()
      11 => self.stages.close()
      12 => self.workspace.close()
      _ => self.control.close()
    }
    self.close_phase += 1
  }
  self.state = Closed
}
