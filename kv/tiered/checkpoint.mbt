///|
/// Only the directory and the current lane may hold a reference. An
/// evicted archive can still have two readers, so check membership too.
pub fn Pool::can_extend(self : Pool, lane : Int32, id : Int32) -> Bool {
  let s = self.slots[lane]
  self.active == lane &&
  !s.missing &&
  s.prefix is Some(a) &&
  a.refs == 2 &&
  self.saved.get(id) is Some(saved) &&
  saved.id == a.id
}

///|
pub fn Pool::seal(
  self : Pool,
  lane : Int32,
  id : Int32,
  rows : Int32,
) -> Unit raise {
  let s = self.slots[lane]
  guard self.active == lane &&
    rows > s.split &&
    rows == s.end_pos &&
    rows % 512 == 0 else {
    fail("invalid KV checkpoint")
  }
  if s.prefix is Some(prefix) {
    guard self.can_extend(lane, id) else { fail("shared KV checkpoint") }
    // A full prefill block restored all planes, including any suffix pages
    // spilled to the private tail during a turn switch. Only append the
    // delta and refresh the small recurrent state at the new boundary.
    self.write_range(prefix, s.split, rows)
    self.rings(lane, prefix, true)
    s.dirty = rows
    s.split = rows
    return
  }
  guard !self.saved.contains(id) else { fail("duplicate KV checkpoint") }
  self.flush(lane)
  let a = s.tail.unwrap()
  self.rings(lane, a, true)
  s.tail = Some(self.allocate())
  a.refs += 1
  s.prefix = Some(a)
  self.saved[id] = a
  s.split = rows
}
