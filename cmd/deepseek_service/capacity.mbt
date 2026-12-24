///|
/// Observe live histories only on demand. Reservations include the output
/// ceiling. The paged pool backs logical positions, not just resident KV.
fn BulkGate::capacity(
  gate : BulkGate,
  q : PrefillTurns,
  decoders : Int32,
  limit : Int32,
  identified : Int32,
) -> Json {
  let snapshot = q.status(
    gate.active.length(),
    pending=gate.pending,
    identified~,
  )
  let mut used = 0
  let mut reserved = 0
  let mut remaining = 0
  for a in gate.active {
    let done = a.history.map_or(0, h => h.length())
    used += done
    reserved += a.budget
    remaining += (a.rows - done).max(0)
  }
  for a in gate.pending {
    remaining += a.rows
  }
  if snapshot is Object(fields) {
    let releases = []
    for a in gate.active {
      if a.published is Some(id) {
        releases.push(Json(id))
      }
    }
    fields["sealed_prefixes"] = Json::array(releases)
    fields["capacity_version"] = 1
    fields["active_decoders"] = Json(decoders)
    fields["kv_used_tokens"] = Json(used)
    fields["kv_reserved_tokens"] = Json(reserved)
    fields["kv_capacity_tokens"] = Json(limit * gate.width)
    fields["remaining_prefill_tokens"] = Json(remaining)
    fields["prefill_tokens_per_second"] = if q.us_per_row == 0UL {
      Json::null()
    } else {
      Json((1000000UL / q.us_per_row).to_int().max(1))
    }
    fields["estimated_wait_ms"] = if remaining == 0 {
      0
    } else if q.us_per_row == 0UL {
      Json::null()
    } else {
      Json::number((remaining.to_uint64() * q.us_per_row / 1000UL).to_double())
    }
  }
  snapshot
}
