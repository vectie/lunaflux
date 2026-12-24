///|
#derive(FromJson, ToJson)
priv struct Stamp {
  id : Int32
  rows : Int32
  scope : String?
  last : Int32
  expires : UInt64
  used : UInt64
  parent : Int32?
}

///|
/// Export server-matched records only. Direct bearer tickets deliberately
/// have a process lifetime. No prompt, image or conversation IDs are saved.
pub fn Book::grant(self : Book, id : Int32) -> Bytes {
  guard self.records.get("internal-\{id}") is Some(r) && r.scope is Some(_) else {
    return b""
  }
  let stamp : Stamp = {
    id,
    rows: r.rows,
    scope: r.scope,
    last: r.last,
    expires: r.expires,
    used: r.used,
    parent: if r.parent == 0 {
      None
    } else {
      Some(r.parent)
    },
  }
  Bytes::from_array(r.digest[:]) +
  @utf8.encode(ToJson::to_json(stamp).stringify())
}

///|
pub fn Book::recover(
  self : Book,
  id : Int32,
  data : Bytes,
  rows_limit : Int32,
  alignment : Int32,
  now : UInt64,
  indexed~ : Bool = false,
) -> Bool {
  guard data.length() > 32 else { return false }
  let r : Stamp = @json.from_json(@json.parse(@utf8.decode(data[32:]))) catch {
    _ => return false
  }
  let key = "internal-\{id}"
  let parent = r.parent.unwrap_or(0)
  let inherited = self.entry(parent).map_or(0, p => p.rows)
  guard (
      parent == 0 ||
      (
        parent < id &&
        self.entry(parent) is Some(root) &&
        root.parent == 0 &&
        root.expires >= r.expires &&
        root.rows < r.rows
      )
    ) &&
    id > 0 &&
    id < 2147483647 &&
    r.id == id &&
    r.scope is Some(s) &&
    !s.is_empty() &&
    r.rows > 0 &&
    r.rows < rows_limit &&
    alignment > 0 &&
    r.rows % alignment == 0 &&
    r.expires > now &&
    r.expires - now <= self.ttl_ms &&
    r.used <= now &&
    !self.records.contains(key) &&
    (self.weight)(r.rows - inherited) <= self.available(0) else {
    return false
  }
  self.next = self.next.max(id)
  self.records[key] = {
    id,
    parent,
    inherited,
    verified: !indexed,
    rows: r.rows,
    scope: r.scope,
    last: r.last,
    expires: r.expires,
    used: r.used,
    digest: FixedArray::makei(32, i => data[i]),
  }
  true
}
