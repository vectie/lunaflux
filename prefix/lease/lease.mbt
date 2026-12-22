///|
/// One book per loaded (model, tokenizer, layout, TP generation). A fresh
/// capability is required in addition to exact token and image equality.
priv struct Record {
  id : Int32
  rows : Int32
  digest : FixedArray[Byte]
  expires : UInt64
  mut used : UInt64
}

///|
pub struct Book {
  priv records : Map[String, Record]
  priv limit : Int32
  priv ttl_ms : UInt64
  priv mut next : Int32
}

///|
pub fn Book::new(limit : Int32, ttl_ms : UInt64) -> Book {
  { records: Map([]), limit, ttl_ms, next: 0, }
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
    record.expires > now &&
    record.rows < ids.length() &&
    identity(ids, record.rows, spans) == record.digest else {
    return (0, 0)
  }
  record.used = now
  (record.id, record.rows)
}

///|
/// Expired and displaced ids leave the directory first. Workers keep
/// already borrowed pages pinned until their own final release.
pub fn Book::expire(
  self : Book,
  now : UInt64,
  reserve~ : Bool = false,
) -> Array[Int32] {
  let remove = []
  let mut oldest = ""
  let mut age = now
  for key, r in self.records {
    if r.expires <= now {
      remove.push(key)
    } else if r.used <= age {
      oldest = key
      age = r.used
    }
  }
  if reserve &&
    self.records.length() - remove.length() >= self.limit &&
    oldest != "" {
    remove.push(oldest)
  }
  remove.map(fn(key) {
    let id = self.records[key].id
    self.records.remove(key)
    id
  })
}

///|
pub fn Book::publish(
  self : Book,
  ids : Array[Int32],
  rows : Int32,
  spans : Array[(Int32, Bytes)],
  now : UInt64,
) -> (String, Int32) raise {
  guard rows > 0 &&
    rows < ids.length() &&
    self.records.length() < self.limit &&
    self.next < 2147483647 else {
    fail("invalid prefix publication")
  }
  let key = "lc1-" + @crypto.bytes_to_hex_string(@store.ticket())
  self.next += 1
  self.records[key] = {
    id: self.next,
    rows,
    digest: identity(ids, rows, spans),
    expires: now + self.ttl_ms,
    used: now,
  }
  (key, self.next)
}

///|
/// Rotate one private capability without reserving a second directory entry.
/// The caller owns the matching archive exclusively through the peer commit.
pub fn Book::advance(
  self : Book,
  ticket : String,
  ids : Array[Int32],
  rows : Int32,
  spans : Array[(Int32, Bytes)],
  now : UInt64,
) -> (String, Int32)? raise {
  let (id, previous) = self.lookup(ticket, ids, spans, now)
  guard id > 0 && rows > previous && rows < ids.length() else { return None }
  let key = "lc1-" + @crypto.bytes_to_hex_string(@store.ticket())
  self.records.remove(ticket)
  self.records[key] = {
    id,
    rows,
    digest: identity(ids, rows, spans),
    expires: now + self.ttl_ms,
    used: now,
  }
  Some((key, id))
}
