///|
/// A pool has exclusive use of its staging area from prepare through
/// completion. Only the preceding, aligned, immutable prefill strips may
/// leave the device. Never export speculative rows or a shared prefix.
priv struct Spill {
  pages : Array[FixedArray[Byte]]
  mut end : Int32
}

///|
fn Spill::new() -> Spill {
  { pages: [], end: 0, }
}

///|
pub fn Pool::stage(self : Pool, lane : Int32, pos : Int32) -> Unit raise {
  let s = self.slots[lane]
  if self.active != lane ||
    s.end_pos != pos ||
    s.split != 0 ||
    s.dirty >= pos ||
    s.dirty % 512 != 0 ||
    pos % 512 != 0 ||
    pos - s.dirty > 4096 ||
    s.missing {
    return
  }
  let spill = self.spill
  for i, p in self.planes {
    let bytes = PAGE * ((pos - s.dirty) / p.tokens)
    if i >= spill.pages.length() {
      spill.pages.push(FixedArray::make(bytes, b'\x00'))
    } else if spill.pages[i].length() < bytes {
      spill.pages[i] = FixedArray::make(bytes, b'\x00')
    }
    self.ctx.copy_to_fixed_host(
      p.buf,
      spill.pages[i],
      (s.dirty / p.tokens * PAGE).to_int64(),
      0L,
      bytes.to_int64(),
    )
  }
  spill.end = pos
}

///|
/// Graph N is running on both devices. Drain the host snapshot of N-1
/// through LunaCake without touching the active device or publishing a
/// ticket. The final strip and side rings remain owned by seal().
pub fn Pool::pipeline(self : Pool, lane : Int32, pos : Int32) -> Unit raise {
  let spill = self.spill
  if spill.end == 0 {
    return
  }
  let s = self.slots[lane]
  guard self.active == lane && spill.end == pos && s.split == 0 && s.dirty < pos else {
    fail("KV spill order")
  }
  let a = s.tail.unwrap()
  for i, p in self.planes {
    let first = s.dirty / p.tokens
    let count = pos / p.tokens - first
    a.store.io(true, p.base + first, count, spill.pages[i])
    self.writes += (count * PAGE).to_int64()
  }
  s.dirty = pos
  spill.end = 0
}
