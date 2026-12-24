///|
/// Estimate the backlog ahead of a new ordinary FIFO arrival. The current
/// rate is measured on this worker. No history means unknown, not zero.
fn PrefillTurns::status(
  q : PrefillTurns,
  active : Int32,
  pending~ : Array[Arrival] = [],
  identified~ : Int32 = 0,
) -> Json {
  let mut rows = 0
  for arrival in pending {
    rows += arrival.rows
  }
  let mut queued = 0
  for i, id in q.ticket {
    if id != 0UL && !q.disconnected[i] {
      rows += q.remaining[i]
      if q.owner != i {
        queued += 1
      }
    }
  }
  let estimate : Json = if rows == 0 {
    0
  } else if q.us_per_row == 0UL {
    Json::null()
  } else {
    Json::number((rows.to_uint64() * q.us_per_row / 1000UL).to_double())
  }
  let status : Json = {
    "active_lanes": active,
    "identified_sessions": identified,
    "unidentified_lanes": active - identified,
    "max_lanes": q.ticket.length(),
    "queued_lanes": queued,
    "remaining_prefill_tokens": rows,
    "estimated_wait_ms": estimate,
  }
  if !pending.is_empty() && status is Object(fields) {
    fields["waiting_for_lane"] = Json(pending.length())
  }
  status
}

///|
fn PrefillTurns::check_client(q : PrefillTurns, lane : Int32) -> Unit raise {
  if q.disconnected[lane] {
    fail("chat client disconnected")
  }
}

///|
/// The inference relay issues one request per connection. Watch EOF after
/// consuming its body. Never interrupt a TP exchange or a paired KV commit.
/// A cancellation of this watcher on normal completion is not a disconnect.
async fn PrefillTurns::watch(
  q : PrefillTurns,
  lane : Int32,
  c : @http.ServerConnection,
) -> Unit {
  ignore(c.read_request()) catch {
    _ => ()
  }
  q.disconnected[lane] = true
  q.changed.broadcast()
  c.close()
}
