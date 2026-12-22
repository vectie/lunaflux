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
}

///|
pub struct Book {
  priv records : Map[String, Record]
  priv limit : Int32
  priv weight : (Int32) -> Int32
  priv ttl_ms : UInt64
  priv mut next : Int32
}

///|
pub fn Book::new(
  limit : Int32,
  ttl_ms : UInt64,
  weight~ : (Int32) -> Int32 = _ => 1,
) -> Book {
  { records: Map([]), limit, weight, ttl_ms, next: 0, }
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
) -> (String, Int32, Int32)? {
  let candidates = []
  for key, record in self.records {
    if record.scope == Some(scope) &&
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
      record.used = now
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
      free -= (self.weight)(record.rows)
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
) -> Array[Int32]? {
  let cost = (self.weight)(rows)
  guard cost > 0 && cost <= self.limit else { return None }
  let mut free = self.available(replacing)
  if free >= cost {
    return Some([])
  }
  let entries = self.records.iter().filter(p => p.1.id != replacing).to_array()
  entries.sort_by((a, b) => a.1.used.compare(b.1.used))
  let removed = []
  for entry in entries {
    let (key, record) = entry
    self.records.remove(key)
    removed.push(record.id)
    free += (self.weight)(record.rows)
    if free >= cost {
      break
    }
  }
  Some(removed)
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
) -> (String, Int32) raise {
  guard rows > 0 &&
    rows < ids.length() &&
    (self.weight)(rows) <= self.available(0) &&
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
    rows,
    scope,
    last: ids[rows - 1],
    digest: identity(ids, rows, spans),
    expires: now + self.ttl_ms,
    used: now,
  }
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
    (self.weight)(rows) <= self.available(previous.id) &&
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
    scope: previous.scope,
    last: ids[rows - 1],
    digest: identity(ids, rows, spans),
    expires: now + self.ttl_ms,
    used: now,
  }
  Some((key, id))
}
