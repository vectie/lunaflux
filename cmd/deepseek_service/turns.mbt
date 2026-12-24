///|
/// One record per admitted lane. A ticket stays live while its owner is
/// interrupted or reaches a time boundary. Only completion or cancellation
/// relinquishes the original FIFO position.
priv struct PrefillTurns {
  ticket : FixedArray[UInt64]
  remaining : FixedArray[Int32]
  hit : FixedArray[Bool]
  small_turn : FixedArray[Bool]
  disconnected : FixedArray[Bool]
  changed : @async.CondVar
  mut serial : UInt64
  mut owner : Int32
  mut bypass_rows : Int32
  mut bypass_ms : UInt64
  mut setup_debt : Int32
  mut us_per_row : UInt64
  mut measured_rows : UInt64
  mut measured_us : UInt64
}

///|
fn PrefillTurns::new(width : Int32) -> PrefillTurns {
  {
    ticket: FixedArray::make(width, 0UL),
    remaining: FixedArray::make(width, 0),
    hit: FixedArray::make(width, false),
    small_turn: FixedArray::make(width, false),
    disconnected: FixedArray::make(width, false),
    changed: @async.CondVar::Cond(),
    serial: 0UL,
    owner: -1,
    bypass_rows: 0,
    bypass_ms: 0UL,
    setup_debt: 0,
    us_per_row: 0UL,
    measured_rows: 0UL,
    measured_us: 0UL,
  }
}

///|
/// Only rows actually restored by both ranks reduce the remaining work.
fn PrefillTurns::join(
  q : PrefillTurns,
  lane : Int32,
  left : Int32,
  restored : Int32,
  user_rows~ : Int32 = 0,
) -> Unit {
  guard! q.ticket[lane] == 0UL
  q.serial += 1UL
  q.ticket[lane] = q.serial
  q.remaining[lane] = left
  q.hit[lane] = restored > left && left <= INTERACTIVE_ROWS
  q.small_turn[lane] = left > INTERACTIVE_ROWS &&
    interactive_input(left, user_rows)
}

///|
/// Short suffixes can interrupt after a chunk. System and tool declarations
/// can also make a small user turn expensive on a cold connection.
const INTERACTIVE_ROWS : Int32 = 2048

///|
fn interactive_input(rows : Int32, user : Int32) -> Bool {
  rows <= INTERACTIVE_ROWS ||
  (rows <= DIRECT_KEYS && user > 0 && user <= INTERACTIVE_ROWS)
}

///|
/// Bound cold setup to one direct-attention window across all callers.
/// Charge actual rows and repay them as the oldest ticket makes progress.
/// Only skip a backlog at least twice the cost of the promoted request.
fn PrefillTurns::setup_turn(q : PrefillTurns, head : Int32) -> Int32 {
  guard head >= 0 && q.bypass_ms < PREFILL_TURN_MS else { return head }
  let mut next = -1
  for i, id in q.ticket {
    if id != 0UL &&
      !q.disconnected[i] &&
      q.small_turn[i] &&
      q.remaining[i] < q.remaining[head] &&
      q.setup_debt + q.remaining[i] <= DIRECT_KEYS &&
      (next < 0 || id < q.ticket[next]) {
      next = i
    }
  }
  guard next >= 0 else { return head }
  // Measure only work ahead of the oldest eligible turn. A later turn
  // cannot count its peers as backlog and jump ahead of them.
  let mut ahead = 0
  for j, older in q.ticket {
    if older != 0UL && older < q.ticket[next] && !q.disconnected[j] {
      ahead += q.remaining[j]
    }
  }
  if ahead >= 2 * q.remaining[next] {
    next
  } else {
    head
  }
}

///|
fn PrefillTurns::choose(q : PrefillTurns) -> Int32 {
  let mut head = -1
  let mut fast = -1
  for i, id in q.ticket {
    if id == 0UL || q.disconnected[i] {
      continue
    }
    if head < 0 || id < q.ticket[head] {
      head = i
    }
    if q.remaining[i] <= INTERACTIVE_ROWS &&
      (
        fast < 0 ||
        q.remaining[i] < q.remaining[fast] ||
        (q.remaining[i] == q.remaining[fast] && id < q.ticket[fast])
      ) {
      fast = i
    }
  }
  if fast >= 0 &&
    q.remaining[fast] < q.remaining[head] &&
    q.bypass_rows < 8 * CHUNK &&
    q.bypass_ms < 8000UL {
    fast
  } else {
    q.setup_turn(head)
  }
}

///|
fn PrefillTurns::take(q : PrefillTurns, lane : Int32) -> Bool {
  if q.owner >= 0 || q.choose() != lane {
    return false
  }
  q.owner = lane
  true
}

///|
/// Even when the oldest turn is owed a step, don't extend it to do
/// extra cold work while a shorter interactive prompt waits.
fn PrefillTurns::pending_priority(q : PrefillTurns) -> Bool {
  for lane, ticket in q.ticket {
    if ticket != 0UL &&
      !q.disconnected[lane] &&
      (
        q.hit[lane] ||
        (
          q.owner >= 0 &&
          q.remaining[lane] <= INTERACTIVE_ROWS &&
          q.remaining[lane] < q.remaining[q.owner]
        )
      ) {
      return true
    }
  }
  false
}

///|
async fn PrefillTurns::wait(q : PrefillTurns, lane : Int32) -> Unit {
  while true {
    q.check_client(lane)
    if q.take(lane) {
      break
    }
    q.changed.wait()
  }
}

///|
/// Charge only completed work. A waiter that goes away during a heartbeat
/// must not consume a turn or leave a reserved owner behind.
fn PrefillTurns::step(
  q : PrefillTurns,
  lane : Int32,
  rows : Int32,
  left : Int32,
  elapsed : UInt64,
) -> Unit {
  guard! q.owner == lane
  q.remaining[lane] = left
  if rows > 0 && elapsed > 0UL {
    // Decay the work and its cost together. A one-row replay tail must
    // pay its full latency without being priced like a 2,048-row strip.
    q.measured_rows = 7UL * q.measured_rows / 8UL + rows.to_uint64()
    q.measured_us = 7UL * q.measured_us / 8UL + elapsed * 1000UL
    q.us_per_row = (q.measured_us / q.measured_rows).max(1UL)
  }
  for i, id in q.ticket {
    if id != 0UL && id < q.ticket[lane] && !q.disconnected[i] {
      q.bypass_rows += rows
      q.bypass_ms += elapsed
      if q.small_turn[lane] {
        q.setup_debt = (q.setup_debt + rows).min(DIRECT_KEYS)
      }
      return
    }
  }
  q.bypass_rows = 0
  q.bypass_ms = 0UL
  q.setup_debt = (q.setup_debt - rows).max(0)
}

///|
fn PrefillTurns::interrupt(q : PrefillTurns, lane : Int32) -> Bool {
  if q.choose() == lane {
    return false
  }
  q.owner = -1
  q.changed.broadcast()
  true
}

///|
fn PrefillTurns::leave(q : PrefillTurns, lane : Int32) -> Unit {
  if q.ticket[lane] != 0UL {
    q.ticket[lane] = 0UL
    q.remaining[lane] = 0
    q.hit[lane] = false
    q.small_turn[lane] = false
    if !q.ticket.any(id => id != 0UL) {
      q.setup_debt = 0
      q.bypass_rows = 0
      q.bypass_ms = 0UL
    }
    if q.owner == lane {
      q.owner = -1
    }
    if q.owner < 0 {
      q.changed.broadcast()
    }
  }
}
