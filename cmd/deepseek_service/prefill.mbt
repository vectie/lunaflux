///|
/// The native shortlist spans 2048 blocks of eight keys. Below this
/// boundary no layer reads the block shortlist.
const DIRECT_KEYS : Int32 = 8 * 2048

///|
const PREFILL_TURN_MS : UInt64 = 30000UL

///|
const KEEPALIVE_MS : UInt64 = 3000UL

///|
/// One turn covers up to the direct attention span. Keep a wall-time
/// bound too, since a late window can take much longer than an early one.
/// A single prompt chunk never queues behind a multi-chunk turn.
fn turn_finished(rows : Int32, elapsed : UInt64, left : Int32) -> Bool {
  turn_exhausted(rows, elapsed) || left == 0
}

///|
fn turn_exhausted(rows : Int32, elapsed : UInt64) -> Bool {
  rows >= DIRECT_KEYS || elapsed >= PREFILL_TURN_MS
}

///|
/// The heartbeat only owns the stream during a queued acquire. No device
/// mutex is held while waiting for the turn or writing to the network.
async fn wait_prefill(
  turns : PrefillTurns,
  lane : Int32,
  c : @http.ServerConnection,
  stream : Bool,
) -> Bool {
  if turns.take(lane) {
    return false
  }
  if !stream {
    turns.wait(lane)
    return true
  }
  @async.with_task_group(group => {
    group.spawn_bg(
      () => {
        while true {
          @async.sleep(KEEPALIVE_MS.to_int())
          c.write(": queued\n\n")
          c.flush()
        }
      },
      no_wait=true,
    )
    turns.wait(lane)
  })
  true
}

///|
/// A verifier pass can be much shorter than a prefill chunk. Give ready
/// decoders up to one measured chunk of wall time before the next chunk
/// takes the pair. Return the remaining time as soon as all decoders drain.
priv struct DecodeShare {
  idle : @async.CondVar
  mut active : Int32
  mut credit_ms : Int32
}

///|
fn DecodeShare::new() -> DecodeShare {
  { idle: @async.CondVar::Cond(), active: 0, credit_ms: 0, }
}

///|
fn DecodeShare::finish(self : DecodeShare) -> Unit {
  self.active -= 1
  if self.active == 0 {
    self.idle.broadcast()
  }
}

///|
async fn DecodeShare::yield_decode(self : DecodeShare) -> Unit {
  let ms = self.credit_ms
  self.credit_ms = 0
  if self.active > 0 && ms > 0 {
    ignore(
      @async.with_timeout_opt(ms, () => {
        while self.active > 0 {
          self.idle.wait()
        }
      }),
    )
  }
}
