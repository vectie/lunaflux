///|
pub fn Book::can_branch(self : Book, base : Int32, rows : Int32) -> Bool {
  self.entry(base) is Some(r) && r.verified && r.parent == 0 && r.rows < rows
}

///|
fn Book::entry(self : Book, id : Int32) -> Record? {
  if id == 0 {
    None
  } else {
    self.records.get("internal-\{id}")
  }
}

///|
pub fn Book::parent(self : Book, id : Int32) -> (Int32, Int32) {
  self.entry(id).map_or((0, 0), r => (r.parent, r.inherited))
}

///|
pub fn Book::pending(self : Book, id : Int32) -> Bool {
  self.entry(id) is Some(r) && !r.verified
}

///|
pub fn Book::confirm(self : Book, id : Int32) -> Unit {
  if self.entry(id) is Some(r) {
    r.verified = true
    self.count("restored")
  }
}

///|
pub fn Book::invalidate(self : Book, id : Int32) -> Array[Int32] {
  let ids = [id]
  for _, record in self.records {
    if record.parent == id {
      ids.push(record.id)
    }
  }
  for i in ids {
    self.records.remove("internal-\{i}")
  }
  self.count("invalid")
  ids
}

///|
pub fn Book::hottest(self : Book) -> Int32 {
  let mut latest = 0UL
  let mut best = 0
  for _, r in self.records {
    if r.used >= latest && !r.verified {
      latest = r.used
      best = r.id
    }
  }
  best
}

///|
pub fn Book::count(self : Book, name : String, amount~ : Int32 = 1) -> Unit {
  self.counts[name] = self.counts.get(name).unwrap_or(0L) + amount.to_int64()
}

///|
pub fn Book::metrics(self : Book, rate_us : UInt64) -> Json {
  let total = self.counts.get("input").unwrap_or(0L)
  let hits = self.counts.get("reused").unwrap_or(0L)
  let pct = (hits * 100L / total.max(1L)).to_int()
  let saved = (hits * rate_us.reinterpret_as_int64() / 1000000L).to_int()
  {
    "cache_limit_mib": Json(self.limit),
    "cache_retained_mib": Json(self.limit - self.available(0)),
    "cache_reuse_pct": Json(pct),
    "cache_saved_seconds": Json(saved),
    "cache_counts": Json(self.counts),
    "indexed": Json(self.records.length()),
    "pending_verification": Json(
      self.records.iter().filter(p => !p.1.verified).count(),
    ),
  }
}

///|
/// The scheduler sees only a scope-bound fingerprint of a complete token
/// prefix. It cannot use this reference to read or open a volume.
pub fn reference(scope : String, ids : Array[Int32], rows : Int32) -> String {
  @crypto.bytes_to_hex_string(
    @crypto.sha256(
      @utf8.encode(scope) + Bytes::from_array(identity(ids, rows, [])[:]),
    ),
  )
}
