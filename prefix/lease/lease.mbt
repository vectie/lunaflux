///|
/// One book per loaded (model, tokenizer, layout, TP generation). Scoped
/// entries belong to the authenticated serving principal. Unscoped entries
/// retain the direct runtime's explicit capability protocol.
priv struct Record {
  id : Int32
  rows : Int32
  scope : String?
  last : Int32
  digest : FixedArray[Byte]
  expires : UInt64
  mut used : UInt64
  parent : Int32
  inherited : Int32
  mut verified : Bool
}

///|
pub struct Book {
  priv records : Map[String, Record]
  priv limit : Int32
  priv weight : (Int32) -> Int32
  priv ttl_ms : UInt64
  priv mut next : Int32
  priv counts : Map[String, Int64]
}

///|
pub fn Book::new(
  limit : Int32,
  ttl_ms : UInt64,
  weight~ : (Int32) -> Int32 = _ => 1,
) -> Book {
  { records: Map([]), limit, weight, ttl_ms, next: 0, counts: Map([]), }
}

///|
fn identity(
  ids : Array[Int32],
  rows : Int32,
  spans : Array[(Int32, Bytes)],
) -> FixedArray[Byte] {
  let input = @buffer.Buffer()
  input.write_int_le(rows)
  for i in 0..<rows {
    input.write_int_le(ids[i])
  }
  let h = @crypto.SHA256::new()
  h.update(input.to_bytes())
  for span in spans {
    if span.0 < rows {
      let tag = @buffer.Buffer()
      tag.write_int_le(span.0)
      tag.write_int_le(span.1.length())
      h.update(tag.to_bytes())
      h.update(span.1)
    }
  }
  h.finalize()
}

///|
pub fn Book::lookup(
  self : Book,
  ticket : String,
  ids : Array[Int32],
  spans : Array[(Int32, Bytes)],
  now : UInt64,
) -> (Int32, Int32) {
  guard self.records.get(ticket) is Some(record) &&
    record.scope is None &&
    record.expires > now &&
    record.rows < ids.length() &&
    identity(ids, record.rows, spans) == record.digest else {
    return (0, 0)
  }
  record.used = now
  (record.id, record.rows)
}

///|
/// Return only a complete, restorable checkpoint. A partial match cannot
/// reconstruct the local attention rings at an arbitrary shorter boundary.
pub fn Book::longest(
  self : Book,
  scope : String,
  ids : Array[Int32],
  spans : Array[(Int32, Bytes)],
  now : UInt64,
  touch~ : Bool = true,
  allowed~ : String? = None,
  ceiling~ : Int32 = 2147483647,
  indexed~ : Bool = false,
) -> (String, Int32, Int32)? {
  let candidates = []
  for key, record in self.records {
    if record.scope == Some(scope) &&
      record.rows <= ceiling &&
      (indexed || record.verified) &&
      (
        record.parent == 0 ||
        (
          self.entry(record.parent) is Some(root) &&
          (root.scope == Some(scope) || root.scope == allowed)
        )
      ) &&
      record.expires > now &&
      record.rows < ids.length() &&
      record.last == ids[record.rows - 1] {
      candidates.push((key, record))
    }
  }
  candidates.sort_by((a, b) => b.1.rows.compare(a.1.rows))
  let mut boundary = 0
  let mut digest : FixedArray[Byte] = []
  for pair in candidates {
    let (key, record) = pair
    if record.rows != boundary {
      boundary = record.rows
      digest = identity(ids, boundary, spans)
    }
    if digest == record.digest {
      if touch {
        record.used = now
        if self.entry(record.parent) is Some(root) {
          root.used = now
        }
      }
      return Some((key, record.id, boundary))
    }
  }
  None
}

///|
fn Book::available(self : Book, replacing : Int32) -> Int32 {
  let mut free = self.limit
  for _, record in self.records {
    if record.id != replacing {
      free -= (self.weight)(record.rows - record.inherited)
    }
  }
  free
}

///|
/// Reserve a whole checkpoint or replace its existing charge. An oversize
/// snapshot must not flush the working set. Pinned readers keep their pages.
pub fn Book::reserve(
  self : Book,
  rows : Int32,
  replacing~ : Int32 = 0,
  parent~ : Int32 = 0,
) -> Array[Int32]? {
  let base = if replacing > 0 { self.parent(replacing).0 } else { parent }
  let inherited = self.entry(base).map_or(0, r => r.rows)
  if base > 0 && (inherited == 0 || inherited >= rows) {
    return None
  }
  let cost = (self.weight)(rows - inherited)
  guard cost > 0 && cost <= self.limit else { return None }
  let mut free = self.available(replacing)
  if free >= cost {
    return Some([])
  }
  let entries = self.records
    .iter()
    .filter(p => p.1.id != replacing && p.1.id != base)
    .to_array()
  entries.sort_by((a, b) => a.1.used.compare(b.1.used))
  // Select the entire victim set before altering the directory. A root
  // can be reclaimed only after its last dependent leaves.
  let removed = []
  let victims = []
  for _ in 0..<2 {
    for entry in entries {
      let (key, record) = entry
      if removed.contains(record.id) ||
        self.records
        .iter()
        .any(p => p.1.parent == record.id && !removed.contains(p.1.id)) {
        continue
      }
      victims.push(key)
      removed.push(record.id)
      free += (self.weight)(record.rows - record.inherited)
      if free >= cost {
        for k in victims {
          self.records.remove(k)
        }
        self.count("evicted", amount=removed.length())
        return Some(removed)
      }
    }
  }
  None
}

///|
pub fn Book::expire(
  self : Book,
  now : UInt64,
  reserve~ : Bool = false,
) -> Array[Int32] {
  let keys = []
  for key, r in self.records {
    if r.expires <= now {
      keys.push(key)
    }
  }
  let removed = keys.map(key => {
    let id = self.records[key].id
    self.records.remove(key)
    id
  })
  if !removed.is_empty() {
    self.count("expired", amount=removed.length())
  }
  if reserve && self.reserve(0) is Some(ids) {
    removed.append(ids)
  }
  removed
}

///|
pub fn Book::publish(
  self : Book,
  ids : Array[Int32],
  rows : Int32,
  spans : Array[(Int32, Bytes)],
  now : UInt64,
  scope~ : String? = None,
  parent~ : Int32 = 0,
) -> (String, Int32) raise {
  let root = self.entry(parent)
  if parent > 0 {
    guard root is Some(r) &&
      r.verified &&
      r.parent == 0 &&
      r.rows < rows &&
      scope is Some(_) &&
      r.expires > now &&
      identity(ids, r.rows, spans) == r.digest else {
      fail("invalid KV branch")
    }
  }
  let inherited = root.map_or(0, r => r.rows)
  guard rows > 0 &&
    rows < ids.length() &&
    (self.weight)(rows - inherited) <= self.available(0) &&
    self.next < 2147483647 else {
    fail("invalid prefix publication")
  }
  self.next += 1
  let key = if scope is Some(_) {
    "internal-\{self.next}"
  } else {
    "lc1-" + @crypto.bytes_to_hex_string(@store.ticket())
  }
  self.records[key] = {
    id: self.next,
    parent,
    inherited,
    verified: true,
    rows,
    scope,
    last: ids[rows - 1],
    digest: identity(ids, rows, spans),
    expires: root.map_or(now + self.ttl_ms, r => r.expires),
    used: now,
  }
  self.count("saved")
  (key, self.next)
}

///|
/// Keep internal identifiers private and rotate direct client capabilities.
/// The caller owns the matching archive exclusively through the peer commit.
pub fn Book::advance(
  self : Book,
  ticket : String,
  ids : Array[Int32],
  rows : Int32,
  spans : Array[(Int32, Bytes)],
  now : UInt64,
) -> (String, Int32)? raise {
  guard self.records.get(ticket) is Some(previous) &&
    previous.expires > now &&
    rows > previous.rows &&
    rows < ids.length() &&
    previous.verified &&
    !self.records.iter().any(p => p.1.parent == previous.id) &&
    (self.weight)(rows - previous.inherited) <= self.available(previous.id) &&
    identity(ids, previous.rows, spans) == previous.digest else {
    return None
  }
  let id = previous.id
  let key = if previous.scope is Some(_) {
    ticket
  } else {
    "lc1-" + @crypto.bytes_to_hex_string(@store.ticket())
  }
  self.records.remove(ticket)
  self.records[key] = {
    id,
    rows,
    parent: previous.parent,
    inherited: previous.inherited,
    verified: true,
    scope: previous.scope,
    last: ids[rows - 1],
    digest: identity(ids, rows, spans),
    expires: self
    .entry(previous.parent)
    .map_or(now + self.ttl_ms, r => r.expires),
    used: now,
  }
  self.count("extended")
  Some((key, id))
}
