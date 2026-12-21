///|
/// Owned by the HTTP task group on a single event loop. Long sequences take
/// exclusive ownership of slot zero because their KV spans the full arena.
pub struct Slots {
  priv occupied : FixedArray[Bool]
  priv shared_limit : Int32
  priv mut exclusive : Bool
  priv mut active : Int32
}

///|
pub fn Slots::new(count : Int32, shared_limit : Int32) -> Slots {
  {
    occupied: FixedArray::make(count, false),
    shared_limit,
    exclusive: false,
    active: 0,
  }
}

///|
pub fn Slots::acquire(
  self : Slots,
  budget : Int32,
  compact~ : Bool = false,
) -> Int32? {
  let large = budget > self.shared_limit
  guard !self.exclusive && (!large || self.active == 0) else { return None }
  for step in 0..<self.occupied.length() {
    let i = if compact && !large {
      (step + 1) % self.occupied.length()
    } else {
      step
    }
    if !self.occupied[i] {
      self.occupied[i] = true
      self.active += 1
      self.exclusive = large
      return Some(i)
    }
  }
  None
}

///|
pub fn Slots::release(self : Slots, slot : Int32) -> Unit {
  guard! self.occupied[slot]
  self.occupied[slot] = false
  self.active -= 1
  self.exclusive = false
}

///|
pub fn Slots::in_use(self : Slots) -> Int32 {
  self.active
}
