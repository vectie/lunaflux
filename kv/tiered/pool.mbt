///|
/// LCKV1 operates on 64 KiB of exact device bytes at a time. One page
/// contains an integral number of rows in all supported planes.
const PAGE = 65536

///|
const BURST = 64

///|
priv struct Plane {
  buf : @device.Allocation
  base : Int32
  tokens : Int32
  owners : FixedArray[Int32]
  marked : FixedArray[Bool]
  indices : FixedArray[Int32]
}

///|
priv struct Archive {
  store : @store.Volume
  id : Int32
  mut refs : Int32
  mut root : Archive?
  mut inherited : Int32
}

///|
fn Archive::release(self : Archive) -> Unit {
  self.refs -= 1
  if self.refs == 0 {
    self.store.close()
    if self.root is Some(root) {
      root.release()
    }
  }
}

///|
priv struct Slot {
  mut tail : Archive?
  mut prefix : Archive?
  mut split : Int32
  mut dirty : Int32
  mut end_pos : Int32
  mut missing : Bool
}

///|
pub struct Pool {
  priv spill : Spill
  priv ctx : @device.Context
  priv planes : Array[Plane]
  priv side : Array[Array[@device.Allocation]]
  priv slots : Array[Slot]
  priv saved : Map[Int32, Archive]
  priv data : FixedArray[Byte]
  priv pages : Int32
  priv side_pages : Int32
  priv mut serial : Int32
  priv mut active : Int32
  priv mut reads : Int64
  priv mut writes : Int64
  priv mut hits : Int64
}

///|
/// Input planes are (allocation, bytes per logical token). Side rings
/// are already disjoint across lanes and move only at a checkpoint.
pub fn Pool::new(
  ctx : @device.Context,
  input : Array[(@device.Allocation, Int32)],
  side : Array[Array[@device.Allocation]],
) -> Pool raise {
  let planes = []
  let mut pages = 0
  for item in input {
    let size = item.0.byte_count().to_int()
    guard size % PAGE == 0 && item.1 > 0 && PAGE % item.1 == 0 else {
      fail("unaligned KV geometry")
    }
    let n = size / PAGE
    planes.push({
      buf: item.0,
      base: pages,
      tokens: PAGE / item.1,
      owners: FixedArray::make(n, 0),
      marked: FixedArray::make(n, false),
      indices: FixedArray::make(n, 0),
    })
    pages += n
  }
  let mut side_pages = 0
  for ring in side[0] {
    guard ring.byte_count().to_int() % PAGE == 0 else { fail("unaligned ring") }
    side_pages += ring.byte_count().to_int() / PAGE
  }
  let probe = @store.Volume::open(pages + side_pages)
  probe.close()
  let slots = Array::makei(side.length(), _ => {
    tail: None,
    prefix: None,
    split: 0,
    dirty: 0,
    end_pos: 0,
    missing: false,
  })
  {
    spill: Spill::new(),
    ctx,
    planes,
    side,
    slots,
    saved: Map([]),
    data: FixedArray::make(BURST * PAGE, b'\x00'),
    pages,
    side_pages,
    serial: 0,
    active: -1,
    reads: 0L,
    writes: 0L,
    hits: 0L,
  }
}

///|
pub fn Pool::io(self : Pool) -> (Int64, Int64, Int64) {
  (self.reads, self.writes, self.hits)
}

///|
pub fn Pool::release(self : Pool, lane : Int32) -> Unit {
  let s = self.slots[lane]
  if self.active == lane {
    self.active = -1
  }
  if s.tail is Some(a) {
    a.release()
  }
  if s.prefix is Some(a) {
    a.release()
  }
  s.tail = None
  s.prefix = None
  s.end_pos = 0
  s.dirty = 0
  s.split = 0
  s.missing = false
}

///|
pub fn Pool::forget(self : Pool, id : Int32) -> Unit {
  if self.saved.get(id) is Some(a) {
    self.saved.remove(id)
    a.release()
  }
}

///|
pub fn Pool::close(self : Pool) -> Unit {
  for lane in 0..<self.slots.length() {
    self.release(lane)
  }
  for _, a in self.saved {
    a.release()
  }
  self.saved.clear()
}

///|
fn Pool::allocate(self : Pool) -> Archive raise {
  guard self.serial < 2147483647 else { fail("KV volume id overflow") }
  self.serial += 1
  {
    store: @store.Volume::open(self.pages + self.side_pages),
    id: self.serial,
    refs: 1,
    root: None,
    inherited: 0,
  }
}

///|
fn Pool::transfer(
  self : Pool,
  archive : Archive,
  buf : @device.Allocation,
  base : Int32,
  start : Int32,
  stop : Int32,
  save : Bool,
) -> Unit raise {
  for pos = start; pos < stop; {
    let n = (stop - pos).min(BURST)
    let bytes = (n * PAGE).to_int64()
    let off = (pos * PAGE).to_int64()
    if save {
      self.ctx.copy_to_fixed_host(buf, self.data, off, 0L, bytes)
      archive.store.io(true, base + pos, n, self.data)
      self.writes += bytes
    } else {
      archive.store.io(false, base + pos, n, self.data)
      self.ctx.copy_from_fixed_host(buf, self.data, 0L, off, bytes)
      self.reads += bytes
    }
    continue pos + n
  }
}

///|
fn Pool::rings(
  self : Pool,
  lane : Int32,
  a : Archive,
  save : Bool,
) -> Unit raise {
  let mut base = self.pages
  if !save {
    a.store.hint(base, self.side_pages)
  }
  for buf in self.side[lane] {
    let n = buf.byte_count().to_int() / PAGE
    self.transfer(a, buf, base, 0, n, save)
    base += n
  }
}

///|
pub fn Pool::begin(
  self : Pool,
  lane : Int32,
  restore : Int32,
  split : Int32,
) -> Unit raise {
  self.release(lane)
  let s = self.slots[lane]
  s.tail = Some(self.allocate())
  if restore > 0 {
    guard self.saved.get(restore) is Some(a) && split > 0 && split % 512 == 0 else {
      fail("KV snapshot unavailable")
    }
    a.refs += 1
    s.prefix = Some(a)
    s.split = split
    s.dirty = split
    s.end_pos = split
    self.rings(lane, a, false)
  }
}

///|
fn Pool::flush(self : Pool, lane : Int32) -> Unit raise {
  let s = self.slots[lane]
  if s.dirty >= s.end_pos {
    return
  }
  self.write_range(s.tail.unwrap(), s.dirty, s.end_pos)
  s.dirty = s.end_pos
}

///|
fn Pool::write_range(
  self : Pool,
  a : Archive,
  start : Int32,
  end : Int32,
) -> Unit raise {
  for p in self.planes {
    let first = start / p.tokens
    let stop = (end + p.tokens - 1) / p.tokens
    self.transfer(a, p.buf, p.base, first, stop, true)
    for i in first..<stop {
      p.owners[i] = a.id
    }
  }
}

///|
/// Append aligned pages generated in another lane's private compact buffers.
/// This never replaces the currently active full-width device mapping.
/// The follower can later restore these pages through the usual prepare.
pub fn Pool::append_compact(
  self : Pool,
  lane : Int32,
  planes : Array[@device.Allocation],
  start : Int32,
  stop : Int32,
) -> Unit raise {
  let s = self.slots[lane]
  guard lane != self.active &&
    start == s.end_pos &&
    start == s.dirty &&
    stop > start &&
    s.prefix is None &&
    planes.length() == self.planes.length() else {
    fail("invalid compact append")
  }
  let a = s.tail.unwrap()
  for i, p in self.planes {
    guard start % p.tokens == 0 &&
      stop % p.tokens == 0 &&
      (stop / p.tokens).to_int64() * PAGE.to_int64() <= planes[i].byte_count() else {
      fail("invalid compact pages")
    }
    self.transfer(a, planes[i], p.base, start / p.tokens, stop / p.tokens, true)
  }
  s.dirty = stop
  s.end_pos = stop
}

///|
fn Slot::source(s : Slot, p : Plane, page : Int32) -> Archive {
  if page * p.tokens < s.split {
    let a = s.prefix.unwrap()
    if page * p.tokens < a.inherited {
      a.root.unwrap()
    } else {
      a
    }
  } else {
    s.tail.unwrap()
  }
}

///|
fn Pool::fetch(
  self : Pool,
  p : Plane,
  a : Archive,
  first : Int32,
  stop : Int32,
) -> Unit raise {
  let mut i = first
  while i < stop {
    if p.owners[i] == a.id {
      self.hits += PAGE.to_int64()
      i += 1
      continue
    }
    let start = i
    while i < stop && p.owners[i] != a.id {
      i += 1
    }
    self.transfer(a, p.buf, p.base, start, i, false)
    for j in start..<i {
      p.owners[j] = a.id
    }
  }
}

///|
/// Swap only dirty ranges. Index planes are dense. For small verification
/// batches restore old value pages on demand after the actual top-k.
pub fn Pool::prepare(
  self : Pool,
  lane : Int32,
  pos : Int32,
  rows : Int32,
) -> Bool raise {
  let s = self.slots[lane]
  let switching = self.active != lane
  guard pos >= s.split &&
    pos <= s.end_pos &&
    (pos >= s.dirty || s.end_pos - pos <= 6) else {
    fail("invalid KV continuation")
  }
  let sparse = pos >= 2048 && rows <= 6
  if switching {
    // Queue index reads before exporting the outgoing dirty ranges.
    for p in self.planes {
      if p.tokens >= 256 || !sparse {
        let cut = s.split / p.tokens
        let end = (pos + p.tokens - 1) / p.tokens
        if cut > 0 {
          let a = s.prefix.unwrap()
          let boundary = a.inherited / p.tokens
          if boundary > 0 && p.owners[0] != a.root.unwrap().id {
            a.root.unwrap().store.hint(p.base, boundary)
          }
          if boundary < cut && p.owners[boundary] != a.id {
            a.store.hint(p.base + boundary, cut - boundary)
          }
        }
        if end > cut && p.owners[cut] != s.tail.unwrap().id {
          s.tail.unwrap().store.hint(p.base + cut, end - cut)
        }
      }
    }
    if self.active >= 0 {
      self.flush(self.active)
    }
    self.active = lane
    s.missing = false
  }
  if switching || (s.missing && !sparse) {
    for p in self.planes {
      let stop = (pos + p.tokens - 1) / p.tokens
      let cut = s.split / p.tokens
      if p.tokens <= 128 && sparse {
        // A partial page must survive an append or a speculative rewind.
        let old = pos / p.tokens
        if old < stop {
          self.fetch(p, s.source(p, old), old, stop)
        }
        if old > 0 && p.owners[old - 1] != s.source(p, old - 1).id {
          s.missing = true
        }
        if old > 0 && !s.missing {
          for j in 0..<old {
            if p.owners[j] != s.source(p, j).id {
              s.missing = true
              break
            }
          }
        }
      } else {
        if cut > 0 {
          let a = s.prefix.unwrap()
          let boundary = a.inherited / p.tokens
          if boundary > 0 {
            self.fetch(p, a.root.unwrap(), 0, boundary)
          }
          self.fetch(p, a, boundary, cut)
        }
        if stop > cut {
          self.fetch(p, s.tail.unwrap(), cut, stop)
        }
      }
    }
    if !sparse {
      s.missing = false
    }
  }
  let a = s.tail.unwrap()
  for p in self.planes {
    let end = (pos + rows + p.tokens - 1) / p.tokens
    guard end <= p.owners.length() else { fail("KV capacity exceeded") }
    for j in (pos / p.tokens)..<end {
      p.owners[j] = a.id
    }
  }
  s.dirty = s.dirty.min(pos)
  s.end_pos = pos + rows
  s.missing
}

///|
/// One attention shortlist per verifier row, shared across heads. Submit
/// readahead for the union before copying any misses to their exact offsets.
pub fn Pool::selected(
  self : Pool,
  plane : Int32,
  selection : Bytes,
  rows : Int32,
  pos : Int32,
  ratio : Int32,
) -> Unit raise {
  let s = self.slots[self.active]
  let p = self.planes[plane]
  let mut n = 0
  for k in 0..<(rows * 512) {
    let j = k * 4
    let idx = selection[j].to_int() |
      (selection[j + 1].to_int() << 8) |
      (selection[j + 2].to_int() << 16) |
      (selection[j + 3].to_int() << 24)
    guard idx >= 0 && idx < (pos + k / 512 + 1) / ratio else {
      fail("invalid selected row")
    }
    let page = idx / (p.tokens / ratio)
    if !p.marked[page] && p.owners[page] != s.source(p, page).id {
      p.marked[page] = true
      p.indices[n] = page
      n += 1
      s.source(p, page).store.hint(p.base + page, 1)
    }
  }
  for k in 0..<n {
    let page = p.indices[k]
    p.marked[page] = false
    self.fetch(p, s.source(p, page), page, page + 1)
  }
}
