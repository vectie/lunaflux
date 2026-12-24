///|
/// TP2 prefill consumes any prompt tail 7..CHUNK in a single 40-layer pass
/// (eliminating multi-pass fragmentation like 55 = 32+8+8+6+1).
fn prefill_rows(left : Int32, tp : Bool) -> Int32 {
  if left >= CHUNK {
    CHUNK
  } else if !tp {
    1
  } else {
    left
  }
}

///|
async fn generate(
  g : GPU,
  t : Tables,
  spec : @tokenizer.TokenizerSpec,
  c : @http.ServerConnection,
  chat : Chat,
  port : String,
  ids : Array[Int32],
  images : Array[VisionInput],
  plan : ToolPlan,
  lane : Int32,
  scope : String?,
  user_start : Int32,
  boundary : Boundary?,
  user_rows : Int32,
  arrival : Arrival,
) -> Json {
  let spans = []
  for img in images {
    g.prefill.check_client(lane)
    g.enter(lane)
    defer g.step.release()
    spans.push((img.start, g.encode_image(img)))
  }
  let text_start = match spans.last() {
    Some((start, data)) => start + data.length() / ROW_BYTES
    None => 0
  }
  let peer = match g.channel {
    Some(c) => c
    None => @socket.Tcp::connect(@socket.Addr::parse("127.0.0.1:" + port))
  }
  defer (if g.tp < 0 { peer.close() })
  let stream = chat.stream.unwrap_or(false)
  let start = @env.now()
  let req = "chatcmpl-\{start}-\{lane}"
  let created = (start / 1000UL).to_int()
  let limit = chat.budget()
  async fn send_delta(delta : Json) -> Unit {
    let data : Json = {
      "id": req,
      "created": created,
      "object": "chat.completion.chunk",
      "model": chat.model,
      "choices": [{ "index": 0, "delta": delta, "finish_reason": Json::null() }],
    }
    c.write("data: " + data.stringify() + "\n\n")
    c.flush()
  }
  let tools = !plan.definitions.is_empty()
  let mut held = !plan.prefix.is_empty()
  let mut sent = 0
  let (parent, restored, reused) = g.begin_request(
    lane, chat, ids, spans, scope, user_rows, boundary,
  )
  defer @async.protect_from_cancel(() => g.release_request(lane))
  let history = Array::makei(reused, i => ids[i])
  arrival.history = Some(history)
  let (final_rows, split, parent_id) = seal_plan(
    g.large[lane] && chat.cache_prompt.unwrap_or(false) && !plan.closed,
    ids.length(),
    if scope is Some(_) {
      boundary.map_or(user_start, b => b.rows)
    } else {
      0
    },
    reused,
    restored,
  )
  let shared = if boundary is Some(b) && final_rows > 0 {
    b.rows
  } else {
    split
  }
  let already_branch = restored > 0 && g.book.unwrap().parent(restored).0 > 0
  let mut base = if shared > 0 && reused == shared && !already_branch {
    restored
  } else {
    0
  }
  if boundary is Some(b) && reused >= b.rows {
    arrival.published = Some(b.reference)
  }
  let mut ticket : String? = None
  let mut token = 0
  let mut heartbeat = start
  let mut service_ms = 0UL
  let mut turn_rows = 0
  let mut turn_start = start
  let mut owns_turn = false
  let mut interrupted = false
  let mut queued = false
  // A page-backed lane is also valid scratch for an unsealed request.
  // The replay tail must never become a restorable boundary.
  let replay = g.pf.replay &&
    replay_safe(
      ids.length(),
      reused,
      spans.is_empty(),
      chat.cache_prompt.unwrap_or(false),
      chat.prompt_cache_key,
      final_rows,
    )
  let eligible = !replay &&
    g.batch.enabled &&
    spans.is_empty() &&
    reused == 0 &&
    ids.length() > 2 * CHUNK
  let offered = { ids, history, packed: 0, shared_ms: 0UL, shared, }
  let mut co_rows = 0
  // Registered before waiting so a disconnected stream drops either its
  // queued ticket or the grant acquired just before cancellation.
  defer g.prefill.leave(lane)
  while history.length() < ids.length() {
    g.prefill.check_client(lane)
    if !owns_turn &&
      g.lanes.length() > 1 &&
      (interrupted || ids.length() - history.length() > CHUNK) {
      let before = @env.now()
      if !interrupted {
        g.prefill.join(
          lane,
          ids.length() - history.length(),
          reused,
          user_rows~,
        )
      }
      if eligible && !interrupted {
        g.batch.waiting[lane] = Some(offered)
      }
      defer (if eligible { g.batch.waiting[lane] = None })
      let waited = wait_prefill(g.prefill, lane, c, stream)
      owns_turn = true
      if interrupted {
        // A pause preserves the original turn and pairing allowance.
        turn_start += @env.now() - before
        interrupted = false
      } else {
        queued = waited
        turn_start = @env.now()
        turn_rows = 0
      }
    }
    if owns_turn {
      g.share.yield_decode()
    }
    // A turn ahead of us may have advanced this history.
    let pos = history.length()
    let save_at = if shared > pos { shared } else { final_rows }
    let (n, depth) = if replay {
      g.pf.replay_strip(
        ids.length() - pos,
        g.prefill.pending_priority() || g.share.active > 0,
      )
    } else if g.tp >= 0 {
      g.pf.strip(
        pos,
        ids.length(),
        save_at,
        g.prefill.pending_priority() || g.share.active > 0 || !spans.is_empty(),
      )
    } else {
      (prefill_rows(ids.length() - pos, false), 40)
    }
    token = {
      g.enter(lane)
      defer g.step.release()
      g.prefill.check_client(lane)
      let begin = @env.now()
      let answer = if eligible &&
        owns_turn &&
        !g.prefill.small_turn[lane] &&
        n == CHUNK &&
        pos + CHUNK < ids.length() &&
        pos + CHUNK <= DIRECT_KEYS &&
        !g.prefill.pending_priority() &&
        can_share_turn(
          queued,
          offered.packed,
          co_rows,
          turn_rows,
          ids.length() - pos,
          begin - turn_start,
        ) &&
        g.batch.find(lane, compact=!g.large[lane]) is Some((follower, p)) {
        co_rows += CHUNK
        packed_step(g, t, peer, offered, follower, p)
      } else {
        advance(
          g,
          t,
          peer,
          history,
          Array::makei(n, fn(j) { ids[pos + j] }),
          pos + n == ids.length(),
          visual=image_chunk(spans, pos, n),
          depth~,
          spill=save_at > pos &&
            reused == 0 &&
            pos > 0 &&
            (shared == 0 || pos < shared),
          ahead=if n >= CHUNK && g.tp >= 0 {
            Array::makei((ids.length() - pos - n).min(g.pf.width), j => {
              ids[pos + n + j]
            })
          } else {
            []
          },
        )
      }
      if save_at > reused && save_at == history.length() {
        let root = shared > 0 && save_at == shared
        let owner = if root && boundary is Some(b) {
          Some(b.scope)
        } else {
          scope
        }
        let extending = if base > 0 || root {
          0
        } else if already_branch {
          restored
        } else {
          parent_id
        }
        if g.checkpoint(ids, save_at, spans, extending, parent, owner, base~)
          is Some((key, id)) {
          ticket = Some(key)
          if root {
            base = id
            if boundary is Some(b) {
              arrival.published = Some(b.reference)
            }
          }
        } else {
          g.book.unwrap().count("unsaved")
        }
      }
      let spent = @env.now() - begin
      service_ms += spent
      if owns_turn {
        g.prefill.step(lane, n, ids.length() - history.length(), spent)
        if n >= CHUNK {
          g.share.credit_ms = spent.min(15000UL).to_int()
        }
      }
      answer
    }
    turn_rows += n
    if owns_turn && history.length() == ids.length() {
      owns_turn = false
      g.prefill.leave(lane)
    } else if owns_turn {
      // Reset the pairing allowance without rejoining behind newer work.
      if turn_finished(
          turn_rows,
          @env.now() - turn_start,
          ids.length() - history.length(),
        ) {
        turn_rows = 0
        turn_start = @env.now()
        queued = false
      }
      if g.prefill.interrupt(lane) {
        owns_turn = false
        interrupted = true
      }
    }
    // SSE comments keep intermediaries alive during long prefills. A
    // disconnected peer also releases its sequence slot before decode.
    if stream && @env.now() - heartbeat >= KEEPALIVE_MS {
      c.write(": prefill\n\n")
      c.flush()
      heartbeat = @env.now()
    }
  }
  g.share.active += 1
  defer g.share.finish()
  let first = @env.now()
  if ids.length() - reused > CHUNK || reused > 0 {
    // Retain the legacy wait metric. Shared work belongs to the owner's
    // service time and also advances the follower during its queue wait.
    println(
      "prefill lane=\{lane} work_ms=\{service_ms} wait_ms=\{first - start - service_ms} paired=\{co_rows} borrowed=\{offered.packed} shared_ms=\{offered.shared_ms}",
    )
  }
  let output = []
  let mut pending = []
  let mut reason = "length"
  let ready = []
  let speculative = g.tp >= 0 &&
    @env.get_env_var("LUNAFLUX_SPECULATIVE") != Some("0")
  let verification = Verification::new()
  let mut accepted = 0
  let mut steps = 0
  while output.length() < limit {
    g.prefill.check_client(lane)
    if token == 1 {
      reason = "stop"
      break
    }
    output.push(token)
    if stream && !held {
      pending.push(token)
      let part = spec.decode_bytes(
        pending[:],
        special_policy=if tools { Preserve } else { Skip },
      )
      if (Some(@utf8.decode(part)) catch { _ => None }) is Some(text) {
        // Delay only a possible protocol prefix, so comparisons and HTML
        // keep streaming even with tools enabled.
        if tools && text.contains(CALL_START) {
          held = true
          pending = []
        } else if !tools || !possible_call_start(text, sent) {
          send_delta({ "role": "assistant", "content": text })
          sent += text.length()
          pending = []
        }
      }
    }
    if stream && held && @env.now() - heartbeat >= KEEPALIVE_MS {
      c.write(": decoding\n\n")
      c.flush()
      heartbeat = @env.now()
    }
    if output.length() == limit {
      break
    }
    if !speculative {
      if g.tp >= 0 {
        steps += 1
      }
      g.enter(lane)
      defer g.step.release()
      token = advance(g, t, peer, history, [token], true)
    } else {
      if ready.is_empty() {
        g.enter(lane)
        defer g.step.release()
        verification.next(
          g,
          t,
          peer,
          history,
          text_start,
          token,
          limit - output.length(),
          ready,
        )
        steps += 1
      }
      token = ready.pop().unwrap()
      // The last committed row is a target correction or a bonus. A
      // verified end marker and any unused tail are never delivered.
      if token != 1 && !ready.is_empty() {
        accepted += 1
      }
    }
  }
  let raw = if tools || !stream {
    @utf8.decode_lossy(
      spec.decode_bytes(
        output[:],
        special_policy=if tools { Preserve } else { Skip },
      ),
    )
  } else {
    ""
  }
  let (text, calls) = tool_reply(plan, raw, req) catch {
    _ =>
      // Never leak a partial protocol block or let it trigger a function.
      if reason == "length" {
        (raw[:sent].to_owned(), [])
      } else {
        fail("invalid function call from model")
      }
  }
  if !calls.is_empty() {
    reason = "tool_calls"
  }
  let usage : Json = {
    "prompt_tokens": ids.length(),
    "prompt_tokens_details": { "cached_tokens": reused },
    "completion_tokens": output.length(),
    "total_tokens": ids.length() + output.length(),
    "completion_tokens_details": {
      "accepted_prediction_tokens": accepted,
      "rejected_prediction_tokens": verification.proposals - accepted,
    },
  }
  if scope is None && ticket is Some(key) && usage is Object(fields) {
    fields["prompt_cache_key"] = Json(key)
  }
  if g.tier is Some(pool) && g.large[lane] {
    let (read, written, kept) = pool.io()
    println(
      "KV lane=\{lane} reuse=\{reused} nvme_read=\{read} nvme_write=\{written} resident=\{kept}",
    )
  }
  if speculative && steps >= 8 {
    verification.report()
  }
  println(
    "steps=\{steps} proposed=\{verification.proposals} accepted=\{accepted} prompt=\{ids.length()} completion=\{output.length()} first_ms=\{first-start} total_ms=\{@env.now()-start}",
  )
  if stream {
    if tools &&
      sent < text.length() &&
      (calls.is_empty() || !text.trim().is_empty()) {
      send_delta({ "role": "assistant", "content": text[sent:].to_owned() })
    }
    if !calls.is_empty() {
      let deltas = calls.mapi((i, call) => call.openai(Some(i)))
      send_delta({ "role": "assistant", "tool_calls": deltas })
    }
    {
      "id": req,
      "created": created,
      "object": "chat.completion.chunk",
      "model": chat.model,
      "choices": [{ "index": 0, "delta": {}, "finish_reason": reason }],
      "usage": usage,
    }
  } else {
    let message : Json = if calls.is_empty() {
      { "role": "assistant", "content": text }
    } else {
      {
        "role": "assistant",
        "content": if text.trim().is_empty() {
          Json::null()
        } else {
          Json(text)
        },
        "tool_calls": calls.map(call => call.openai(None)),
      }
    }
    {
      "id": req,
      "created": created,
      "object": "chat.completion",
      "model": chat.model,
      "choices": [{ "index": 0, "message": message, "finish_reason": reason }],
      "usage": usage,
    }
  }
}
