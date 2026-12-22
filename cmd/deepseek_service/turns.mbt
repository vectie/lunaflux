///|
/// One record per admitted lane. A ticket stays live while its owner is
/// interrupted. Only a completed, rotated or cancelled turn loses its place.
priv struct PrefillTurns {
  ticket : FixedArray[UInt64]
  remaining : FixedArray[Int32]
  hit : FixedArray[Bool]
  changed : @async.CondVar
  mut serial : UInt64
  mut owner : Int32
  mut bypass_rows : Int32
  mut bypass_ms : UInt64
}

///|
fn PrefillTurns::new(width : Int32) -> PrefillTurns {
  {
    ticket: FixedArray::make(width, 0UL),
    remaining: FixedArray::make(width, 0),
    hit: FixedArray::make(width, false),
    changed: @async.CondVar::Cond(),
    serial: 0UL,
    owner: -1,
    bypass_rows: 0,
    bypass_ms: 0UL,
  }
}

///|
/// Only rows actually restored by both ranks reduce the remaining work.
fn PrefillTurns::join(
  q : PrefillTurns,
  lane : Int32,
  left : Int32,
  restored : Int32,
) -> Unit {
  guard! q.ticket[lane] == 0UL
  q.serial += 1UL
  q.ticket[lane] = q.serial
  q.remaining[lane] = left
  q.hit[lane] = restored > left && left <= DIRECT_KEYS
}

///|
/// Two direct spans cover a tool-rich first turn as well as short cache
/// continuations. Rank by measured work, never by client or cache handle.
/// Long prompts still rotate FIFO. Short arrivals collectively owe the
/// oldest ticket a step after eight chunks or eight seconds of device work.
const INTERACTIVE_ROWS : Int32 = 2 * DIRECT_KEYS

///|
fn PrefillTurns::choose(q : PrefillTurns) -> Int32 {
  let mut head = -1
  let mut fast = -1
  for i, id in q.ticket {
    if id == 0UL {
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
    head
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
  while !q.take(lane) {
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
  for id in q.ticket {
    if id != 0UL && id < q.ticket[lane] {
      q.bypass_rows += rows
      q.bypass_ms += elapsed
      return
    }
  }
  q.bypass_rows = 0
  q.bypass_ms = 0UL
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
    if q.owner == lane {
      q.owner = -1
    }
    if q.owner < 0 {
      q.changed.broadcast()
    }
  }
}
