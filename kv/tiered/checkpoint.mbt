///|
/// Charge the occupied plane pages plus all recurrent state, rounded up
/// once per retained volume. Private active tails have a separate lifetime.
pub fn Pool::checkpoint_mib(self : Pool, rows : Int32) -> Int32 {
  let mut pages = self.side_pages
  for p in self.planes {
    pages += (rows + p.tokens - 1) / p.tokens
  }
  let per_mib = 1024 * 1024 / PAGE
  (pages + per_mib - 1) / per_mib
}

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
  branch~ : Bool = false,
) -> Unit raise {
  let s = self.slots[lane]
  guard self.active == lane &&
    rows > s.split &&
    rows == s.end_pos &&
    rows % 512 == 0 else {
    fail("invalid KV checkpoint")
  }
  if s.prefix is Some(prefix) && self.saved.contains(id) {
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
  if s.prefix is Some(prefix) {
    guard !s.missing else { fail("incomplete KV fork") }
    if branch {
      // Transfer the lane's existing reference. Only a root may be
      // inherited, and only on complete pages of every plane.
      guard prefix.root is None && self.planes.all(p => s.split % p.tokens == 0) else {
        fail("invalid KV parent")
      }
      let tail = s.tail.unwrap()
      tail.root = Some(prefix)
      tail.inherited = s.split
    } else {
      self.write_range(s.tail.unwrap(), 0, s.split)
      prefix.release()
    }
    s.prefix = None
  }
  self.flush(lane)
  let a = s.tail.unwrap()
  self.rings(lane, a, true)
  s.tail = Some(self.allocate())
  a.refs += 1
  s.prefix = Some(a)
  self.saved[id] = a
  s.split = rows
}

///|
/// Publish just the sealed prefix, never a lane's mutable tail.
pub fn Pool::retain(self : Pool, id : Int32, grant : Bytes) -> Bool {
  if self.saved[id].store.save(id, grant) {
    return true
  }
  discard(id)
  false
}

///|
pub fn discard(id : Int32) -> Unit {
  @store.discard(id)
}

///|
pub fn Pool::inspect(self : Pool, id : Int32, maximum : Int32) -> Bytes? {
  let a = self.allocate() catch { _ => return None }
  defer a.release()
  a.store.restore(id, maximum, index_only=true)
}

///|
/// A fresh owner serial is essential. Page residency tags are local to
/// this process and must never be reconstructed from a prefix ticket.
pub fn Pool::recover(
  self : Pool,
  id : Int32,
  maximum : Int32,
  parent~ : Int32 = 0,
  inherited~ : Int32 = 0,
) -> Bytes? {
  guard !self.saved.contains(id) else { return None }
  let a = self.allocate() catch { _ => return None }
  guard a.store.restore(id, maximum) is Some(grant) else {
    a.release()
    return None
  }
  if parent > 0 {
    guard self.saved.get(parent) is Some(root) &&
      root.root is None &&
      inherited > 0 &&
      self.planes.all(p => inherited % p.tokens == 0) else {
      a.release()
      return None
    }
    root.refs += 1
    a.root = Some(root)
    a.inherited = inherited
  }
  self.saved[id] = a
  Some(grant)
}
