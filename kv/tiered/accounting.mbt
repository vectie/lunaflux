///|
/// Count each physical archive once, including a detached root still
/// pinned by a live reader. Pages cover only that volume's own extent.
pub fn Pool::accounting(self : Pool) -> Json {
  let live : Map[Int32, Archive] = Map([])
  let saved = Set([])
  let tails = Set([])
  fn add(a : Archive) {
    live[a.id] = a
    if a.root is Some(root) {
      live[root.id] = root
    }
  }
  for _, a in self.saved {
    add(a)
    saved.insert(a.id)
  }
  for slot in self.slots {
    if slot.prefix is Some(a) {
      add(a)
    }
    if slot.tail is Some(a) {
      add(a)
      tails.insert(a.id)
    }
  }
  let mut retained = 0
  let mut temporary = 0
  let mut pinned = 0
  let mut reads = 0UL
  let mut writes = 0UL
  let mut branches = 0
  for id, a in live {
    let (r, w, pages) = a.store.usage()
    reads = r
    writes = w
    if saved.contains(id) {
      retained += pages
      if a.root is Some(_) {
        branches += 1
      }
    } else if tails.contains(id) {
      temporary += pages
    } else {
      pinned += pages
    }
  }
  {
    "retained_pages": Json(retained),
    "temporary_pages": Json(temporary),
    "pinned_pages": Json(pinned),
    "branches": Json(branches),
    "read_bytes": Json(reads),
    "write_bytes": Json(writes),
  }
}
