///|
/// A validated request can wait for its session without occupying a GPU
/// lane. Only a trusted relay scope can namespace a conversation hint.
/// A cache key alone never implies conversation ownership.
fn turn_session(scope : String?, hint : String?) -> (String, String)? {
  guard scope is Some(owner) &&
    hint is Some(id) &&
    !id.is_empty() &&
    id.length() <= 256 else {
    return None
  }
  Some((owner, id))
}

///|
priv struct Arrival {
  session : (String, String)?
  rows : Int32
  budget : Int32
  mut history : Array[Int32]?
  bulk : Bool
  mut ready : Bool
  mut published : String?
}

///|
fn Arrival::new(
  rows : Int32,
  user : Int32,
  session : (String, String)?,
  output~ : Int32 = 0,
) -> Arrival {
  {
    rows,
    session,
    budget: rows + output,
    history: None,
    bulk: !interactive_input(rows, user),
    ready: false,
    published: None,
  }
}

///|
/// A single event loop owns admission and the physical slots. Keep one
/// short-input lane on the eight-way paged worker. Waiting bodies are
/// bounded by one more wave, regardless of the number of client IDs.
priv struct BulkGate {
  width : Int32
  paged : Bool
  changed : @async.CondVar
  active : Array[Arrival]
  pending : Array[Arrival]
}

///|
fn BulkGate::new(width : Int32, paged : Bool) -> BulkGate {
  { width, paged, changed: @async.CondVar::Cond(), active: [], pending: [], }
}

///|
fn BulkGate::can_start(
  self : BulkGate,
  t : Arrival,
  before : Int32,
  immediate~ : Bool = false,
) -> Bool {
  guard self.active.length() < self.width else { return false }
  let mut bulk = 0
  for a in self.active {
    if t.session is Some(_) && a.session == t.session {
      return false
    }
    if a.bulk {
      bulk += 1
    }
  }
  if !immediate &&
    t.bulk &&
    self.paged &&
    self.width == MAX_LANES &&
    bulk >= self.width - 1 {
    return false
  }
  if t.session is Some(_) {
    for i in 0..<before {
      if self.pending[i].session == t.session {
        return false
      }
    }
  }
  true
}

///|
fn BulkGate::enter(
  self : BulkGate,
  t : Arrival,
  immediate~ : Bool = false,
) -> Bool {
  if self.can_start(t, self.pending.length(), immediate~) {
    self.active.push(t)
    t.ready = true
  } else if !immediate &&
    self.paged &&
    self.pending.length() < self.width &&
    (
      t.session is Some(_) ||
      (
        self.width == MAX_LANES &&
        t.bulk &&
        !self.pending.any(a => a.session is None)
      )
    ) {
    self.pending.push(t)
  } else {
    return false
  }
  true
}

///|
/// Reserve a freed permit before waking waiters. A new socket cannot
/// steal it while the previous waiter is cancelling its EOF watcher.
fn BulkGate::leave(self : BulkGate, t : Arrival) -> Unit {
  let list = if t.ready { self.active } else { self.pending }
  for i, a in list {
    if physical_equal(a, t) {
      ignore(list.remove(i))
      break
    }
  }
  let mut i = 0
  while i < self.pending.length() {
    let a = self.pending[i]
    if self.can_start(a, i) {
      self.active.push(self.pending.remove(i))
      a.ready = true
      self.changed.broadcast()
    } else {
      i += 1
    }
  }
}

///|
async fn open_stream(c : @http.ServerConnection) -> Unit {
  c.send_response(200, "OK", extra_headers={
    "Connection": "close",
    "Content-Type": "text/event-stream",
    "Cache-Control": "no-cache",
  })
  c.flush()
}

///|
async fn BulkGate::wait(
  self : BulkGate,
  t : Arrival,
  c : @http.ServerConnection,
  stream : Bool,
) -> Unit {
  if stream {
    open_stream(c)
  }
  let closed = Ref(false)
  @async.with_task_group(group => {
    group.spawn_bg(
      () => {
        ignore(c.read_request()) catch {
          _ => ()
        }
        closed.val = true
        self.changed.broadcast()
      },
      no_wait=true,
    )
    if stream {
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
    }
    while !t.ready && !closed.val {
      self.changed.wait()
    }
  })
  if closed.val {
    fail("chat client disconnected")
  }
}
