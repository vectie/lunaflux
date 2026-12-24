///|
priv struct Boundary {
  scope : String
  rows : Int32
  reference : String
}

///|
/// At most one immutable base. Caller data following the first system
/// and tools segment cannot enter the relay's approved template scope.
fn boundary_for(
  owner : String?,
  template : String?,
  ids : Array[Int32],
  first : Int32,
  last : Int32,
) -> Boundary? {
  guard owner is Some(private_scope) && ids.length() > CHUNK else {
    return None
  }
  let approved = first >= CHUNK && template is Some(_)
  let scope = if approved {
    "template/" + template.unwrap()
  } else {
    private_scope
  }
  let end = if first >= CHUNK { first } else { last }
  let rows = end.min(ids.length() - 1) / CHUNK * CHUNK
  if rows == 0 {
    return None
  }
  Some({ scope, rows, reference: @lease.reference(scope, ids, rows), })
}

///|
fn best_match(
  book : @lease.Book,
  owner : String,
  ids : Array[Int32],
  spans : Array[(Int32, Bytes)],
  boundary : Boundary?,
  now : UInt64,
  indexed~ : Bool = false,
  touch~ : Bool = false,
) -> (String, Int32, Int32)? {
  let allowed = boundary.map(b => b.scope)
  let own = book.longest(owner, ids, spans, now, indexed~, touch~, allowed~)
  if boundary is Some(b) &&
    b.scope != owner &&
    own.map_or(0, x => x.2) < b.rows &&
    book.longest(b.scope, ids, spans, now, indexed~, touch~, ceiling=b.rows)
    is Some(found) &&
    found.2 == b.rows {
    return Some(found)
  }
  own
}

///|
fn GPU::cache_status(g : GPU, snapshot : Json) -> Json {
  if snapshot is Object(fields) &&
    g.book is Some(book) &&
    g.tier is Some(pool) &&
    book.metrics(g.prefill.us_per_row) is Object(metrics) {
    for k, v in metrics {
      fields[k] = v
    }
    fields["storage"] = pool.accounting()
    fields["input_limit"] = Json(INPUT_LIMIT)
    fields["default_output_tokens"] = Json(DEFAULT_OUTPUT)
    fields["max_output_tokens"] = Json(OUTPUT_LIMIT)
    fields["dense_tiles"] = Json(g.pf.dense_tiles)
    fields["replay_unsealed"] = Json(g.pf.replay)
  }
  snapshot
}
