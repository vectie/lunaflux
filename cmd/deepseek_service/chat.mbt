///|
const MODEL = "deepseek-v4.1-flash-1214"

///|
const CHUNK = 512

///|
const INPUT_LIMIT = 524288

///|
const OUTPUT_LIMIT = 16384

///|
const CAPACITY : Int32 = INPUT_LIMIT + OUTPUT_LIMIT

///|
const BODY_LIMIT = 8388608

///|
#derive(FromJson)
priv struct Message {
  role : String
  content : Json
  tool_calls : Array[Json]?
  tool_call_id : String?
}

///|
#derive(FromJson)
priv struct Chat {
  model : String
  messages : Array[Message]
  max_tokens : Int32?
  max_completion_tokens : Int32?
  stream : Bool?
  cache_prompt : Bool?
  prompt_cache_key : String?
  tools : Array[Json]?
  tool_choice : Json?
  parallel_tool_calls : Bool?
}

///|
fn Chat::budget(chat : Chat) -> Int32 {
  chat.max_completion_tokens.unwrap_or(chat.max_tokens.unwrap_or(128))
}

///|
fn Chat::valid_budget(chat : Chat) -> Bool {
  chat.budget() > 0 && chat.budget() <= OUTPUT_LIMIT
}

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
async fn reply(
  c : @http.ServerConnection,
  status : Int32,
  value : Json,
) -> Unit {
  c.send_response(status, if status == 200 { "OK" } else { "Error" }, extra_headers={
    "Content-Type": "application/json",
  })
  c.write(value.stringify())
  c.end_response()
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
) -> Json {
  let spans = []
  for img in images {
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
  if stream {
    c.send_response(200, "OK", extra_headers={
      "Content-Type": "text/event-stream",
      "Cache-Control": "no-cache",
    })
    c.flush()
  }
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
  let reused = g.begin_request(lane, chat, ids, spans)
  defer @async.protect_from_cancel(() => g.release_request(lane))
  let history = Array::makei(reused, i => ids[i])
  let save_at = if reused == 0 &&
    g.large[lane] &&
    chat.cache_prompt.unwrap_or(false) {
    (ids.length() - 1) / CHUNK * CHUNK
  } else {
    0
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
  let eligible = g.batch.enabled &&
    spans.is_empty() &&
    reused == 0 &&
    g.large[lane] &&
    ids.length() > 2 * CHUNK
  let offered = { ids, history, packed: 0, }
  let mut co_rows = 0
  // Registered before waiting so a disconnected stream drops either its
  // queued ticket or the grant acquired just before cancellation.
  defer g.prefill.leave(lane)
  while history.length() < ids.length() {
    if !owns_turn &&
      g.lanes.length() > 1 &&
      (interrupted || ids.length() - history.length() > CHUNK) {
      let before = @env.now()
      if !interrupted {
        g.prefill.join(lane, ids.length() - history.length(), reused)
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
    let n = prefill_rows(ids.length() - pos, g.tp >= 0)
    token = {
      g.enter(lane)
      defer g.step.release()
      let begin = @env.now()
      let answer = if eligible &&
        owns_turn &&
        n == CHUNK &&
        pos + CHUNK < ids.length() &&
        pos + CHUNK <= DIRECT_KEYS &&
        can_share_turn(
          queued,
          offered.packed,
          co_rows,
          turn_rows,
          ids.length() - pos,
          begin - turn_start,
        ) &&
        g.batch.find(lane) is Some((second, p)) {
        co_rows += CHUNK
        packed_step(g, t, peer, history, ids, second, p)
      } else {
        advance(
          g,
          t,
          peer,
          history,
          Array::makei(n, fn(j) { ids[pos + j] }),
          pos + n == ids.length(),
          visual=image_chunk(spans, pos, n),
        )
      }
      if save_at == history.length() {
        ticket = Some(g.checkpoint(ids, save_at, spans))
      }
      let spent = @env.now() - begin
      service_ms += spent
      if owns_turn {
        g.prefill.step(lane, n, ids.length() - history.length(), spent)
        if n == CHUNK {
          g.share.credit_ms = spent.min(15000UL).to_int()
        }
      }
      answer
    }
    turn_rows += n
    if owns_turn &&
      turn_finished(
        turn_rows,
        @env.now() - turn_start,
        ids.length() - history.length(),
      ) {
      owns_turn = false
      g.prefill.leave(lane)
    } else if owns_turn && g.prefill.interrupt(lane) {
      owns_turn = false
      interrupted = true
    }
    // SSE comments keep intermediaries alive during long prefills. A
    // disconnected peer also releases its sequence slot before decode.
    if stream && @env.now() - heartbeat >= 15000UL {
      c.write(": prefill\n\n")
      c.flush()
      heartbeat = @env.now()
    }
  }
  g.share.active += 1
  defer g.share.finish()
  let first = @env.now()
  if ids.length() - reused > CHUNK {
    println(
      "prefill lane=\{lane} work_ms=\{service_ms} wait_ms=\{first - start - service_ms} paired=\{co_rows} borrowed=\{offered.packed}",
    )
  }
  let output = []
  let mut pending = []
  let mut reason = "length"
  let ready = []
  let speculative = g.tp >= 0 &&
    @env.get_env_var("LUNAFLUX_SPECULATIVE") != Some("0")
  let drafts = @draft.CopyFirstDrafter::new()
  let scratch = FixedArray::make(5, 0)
  let inputs = FixedArray::make(6, 0)
  let committed = FixedArray::make(6, 0)
  let mut proposed = 0
  let mut accepted = 0
  let mut steps = 0
  while output.length() < limit {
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
    if stream && held && @env.now() - heartbeat >= 15000UL {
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
        let base = history.length()
        history.push(token)
        let left = limit - output.length()
        let copied = drafts.propose(history[text_start:], [], scratch)
        let fallback = if copied == 0 && left > 1 && base > 0 {
          ignore(t.prefetch(history))
          dspark_draft(g, peer, token, base)
        } else {
          []
        }
        let step = drafts.prepare_verify_batch(
          token,
          history[text_start:],
          [],
          fallback[:],
          scratch,
          inputs,
          max_block=(left - 1).max(1),
        )
        ignore(history.pop())
        let batch = Array::makei(if left == 1 { 1 } else { step.verify_rows }, fn(
          i,
        ) {
          inputs[i]
        })
        let picks = verify_rows(g, t, peer, history, batch, true)
        let n = if left == 1 {
          committed[0] = picks[0]
          1
        } else {
          @draft.verify_speculative_batch(step, batch[:], picks[:], committed)
        }
        steps += 1
        proposed += batch.length() - 1
        rewind(history, base + n)
        for i in 0..<n {
          ready.push(committed[n - i - 1])
        }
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
      "rejected_prediction_tokens": proposed - accepted,
    },
  }
  if ticket is Some(key) && usage is Object(fields) {
    fields["prompt_cache_key"] = Json(key)
  }
  if g.tier is Some(pool) && g.large[lane] {
    let (read, written, kept) = pool.io()
    println(
      "KV lane=\{lane} reuse=\{reused} nvme_read=\{read} nvme_write=\{written} resident=\{kept}",
    )
  }
  println(
    "steps=\{steps} proposed=\{proposed} accepted=\{accepted} prompt=\{ids.length()} completion=\{output.length()} first_ms=\{first-start} total_ms=\{@env.now()-start}",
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

///|
async fn serve(
  g : GPU,
  t : Tables,
  spec : @tokenizer.TokenizerSpec,
  addr : String,
  port : String,
) -> Unit {
  let credential = @env.get_env_var("LUNAFLUX_RUNTIME_TOKEN")
  guard addr.has_prefix("127.0.0.1:") &&
    credential.map_or(true, s => s.length() >= 32) else {
    fail("require loopback and a valid runtime credential")
  }
  let server = @http.Server(@socket.Addr::parse(addr))
  defer server.close()
  let width = g.lanes.length()
  let limit = if g.tier is Some(_) { CAPACITY } else { shared_tokens(width) }
  let slots = @slots.Slots::new(width, limit)
  println("first-stage ready parallel=\{width} shared_tokens=\{limit}")
  server.run_forever(
    async fn(req, body, c) {
      if credential is Some(token) {
        guard req.headers.get("Authorization") is Some(bearer) &&
          authorized(bearer, token) else {
          reply(c, 401, { "error": "unauthorized" })
          return
        }
      }
      match (req.meth, req.path) {
        (Get, "/health" | "/healthz") => reply(c, 200, { "status": "ok" })
        (Get, "/v1/models") =>
          reply(c, 200, {
            "object": "list",
            "data": [
              {
                "id": MODEL,
                "object": "model",
                "owned_by": "lunaflux",
                "input_modalities": if g.tp == 0 {
                  ["text", "image"]
                } else {
                  ["text"]
                },
                "supports_tool_calls": true,
                "max_concurrent_requests": width,
                "shared_sequence_tokens": limit,
                "nvme_paging": g.tier is Some(_),
                "max_model_len": CAPACITY,
                "max_input_tokens": INPUT_LIMIT,
                "max_output_tokens": OUTPUT_LIMIT,
              },
            ],
          })
        (Post, "/v1/chat/completions") => {
          let b = @buffer.Buffer()
          while body.read_some(max_len=8192) is Some(part) {
            if b.length() + part.length() > BODY_LIMIT {
              reply(c, 413, { "error": "request too large" })
              return
            }
            b.write_bytesview(part)
          }
          let chat = parse_chat(@json.parse(@utf8.decode(b.to_bytes()))) catch {
            _ => {
              reply(c, 400, { "error": "invalid chat request" })
              return
            }
          }
          if chat.model != MODEL {
            reply(c, 404, { "error": "unknown model" })
            return
          }
          if !chat.valid_budget() {
            reply(c, 400, { "error": "invalid max_tokens" })
            return
          }
          let images = []
          let (ids, plan) = try {
            let plan = tool_plan(chat)
            (encode(spec, chat.messages, images~, plan~), plan)
          } catch {
            _ => {
              reply(c, 400, {
                "error": "invalid message, tools or inline image, or input exceeds 524288 tokens",
              })
              return
            }
          }
          if !images.is_empty() && g.tp < 0 {
            reply(c, 400, { "error": "images require TP2" })
            return
          }
          guard slots.acquire(
              ids.length() + chat.budget(),
              compact=g.tier is Some(_) && !chat.large(ids.length(), width),
            )
            is Some(lane) else {
            reply(c, 503, { "error": "busy" })
            return
          }
          // Clients submit the next turn as soon as [DONE] arrives. Wait
          // for both ranks to retire the KV view and free the host slot
          // before publishing completion. Keep deltas streaming meanwhile.
          let final_frame = try {
            defer slots.release(lane)
            println("admit lane=\{lane} active=\{slots.in_use()}")
            generate(g, t, spec, c, chat, port, ids, images, plan, lane)
          } catch {
            e => {
              println("generation failed: \{e}")
              if chat.stream.unwrap_or(false) {
                c.close()
              } else {
                reply(c, 502, { "error": "inference failed" })
              }
              return
            }
          }
          if chat.stream.unwrap_or(false) {
            c.write("data: " + final_frame.stringify() + "\n\ndata: [DONE]\n\n")
            c.end_response()
          } else {
            reply(c, 200, final_frame)
          }
        }
        _ => reply(c, 404, { "error": "unknown endpoint" })
      }
    },
    allow_failure=true,
  )
}

///|
fn authorized(bearer : String, token : String) -> Bool {
  let expected = "Bearer " + token
  guard bearer.length() == expected.length() else { return false }
  let mut d = 0
  for i in 0..<expected.length() {
    d = d | (expected[i].to_int() ^ bearer[i].to_int())
  }
  d == 0
}
