///|
// Socket reads yield even if more data is already buffered. A zero timer
// can resume the GPU after a single fragment. Grant the event loop one
// timer tick when a body makes progress, never wait for an idle sender.
priv struct Ingress {
  mut pending : Bool
}

///|
fn Ingress::take_tick_ms(self : Ingress) -> Int32 {
  if self.pending {
    self.pending = false
    1
  } else {
    0
  }
}

///|
// Each socket read can yield to a multi-second GPU step. Drain queued
// data in large reads, including for chunked bodies without a length.
// Keep the actual byte limit independent of the advertised length.
fn request_read_size(header : String?) -> Int32 {
  let window = 256 * 1024
  guard header is Some(value) &&
    (Some(@string.parse_int(value)) catch { _ => None }) is Some(n) &&
    n > 0 else {
    return window
  }
  n.min(window)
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
async fn serve(
  g : GPU,
  t : Tables,
  spec : @tokenizer.TokenizerSpec,
  addr : String,
  port : String,
) -> Unit {
  let credential = @env.get_env_var("LUNAFLUX_RUNTIME_TOKEN")
  let dedicated = @env.get_env_var("LUNAFLUX_DEDICATED_PREFIX") == Some("1")
  guard addr.has_prefix("127.0.0.1:") &&
    credential.map_or(true, s => s.length() >= 32) else {
    fail("require loopback and a valid runtime credential")
  }
  let server = @http.Server(@socket.Addr::parse(addr))
  defer server.close()
  let width = g.lanes.length()
  let limit = if g.tier is Some(_) { CAPACITY } else { shared_tokens(width) }
  let slots = @slots.Slots::new(width, limit)
  let identified = Ref(0)
  let gate = BulkGate::new(width, g.tier is Some(_))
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
        (Get, "/health" | "/healthz") => {
          let ok = if g.tp == 0 && g.share.active == 0 {
            g.ping_peer()
          } else {
            g.peer_healthy
          }
          if ok {
            reply(c, 200, { "status": "ok" })
          } else {
            reply(c, 503, { "status": "unhealthy", "reason": "tp_peer_down" })
          }
        }
        (Get, "/status") =>
          reply(
            c,
            200,
            g.cache_status(
              gate.capacity(g.prefill, g.share.active, limit, identified.val),
            ),
          )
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
                "default_output_tokens": DEFAULT_OUTPUT,
                "max_output_tokens": OUTPUT_LIMIT,
              },
            ],
          })
        (Post, "/v1/chat/completions" | "/v1/chat/estimate") => {
          let estimate = req.path == "/v1/chat/estimate"
          if estimate && credential is None {
            reply(c, 404, { "error": "unknown endpoint" })
            return
          }
          let started = @env.now()
          let window = request_read_size(req.headers.get("Content-Length"))
          let b = @buffer.Buffer()
          let mut reads = 0
          g.ingress.pending = true
          while body.read_some(max_len=window) is Some(part) {
            if b.length() + part.length() > BODY_LIMIT {
              reply(c, 413, { "error": "request too large" })
              return
            }
            reads += 1
            g.ingress.pending = true
            b.write_bytesview(part)
          }
          let received = @env.now()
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
            reply(c, 400, {
              "error": "max_tokens must be between 1 and \{OUTPUT_LIMIT}",
            })
            return
          }
          let images = []
          let user_start = Ref(0)
          let template_end = Ref(0)
          let (ids, plan) = try {
            let plan = tool_plan(chat)
            (
              encode(
                spec,
                chat.messages,
                images~,
                plan~,
                user_start~,
                template_end~,
              ),
              plan,
            )
          } catch {
            PromptError::InvalidTurn => {
              reply(c, 400, {
                "error": "invalid message order or incomplete tool results",
              })
              return
            }
            PromptError::InputTooLong => {
              reply(c, 400, { "error": "input exceeds \{INPUT_LIMIT} tokens" })
              return
            }
            _ => {
              reply(c, 400, {
                "error": "invalid message, tools or inline image",
              })
              return
            }
          }
          if !images.is_empty() && g.tp < 0 {
            reply(c, 400, { "error": "images require TP2" })
            return
          }
          let scope = if credential is Some(_) && g.tier is Some(_) {
            prefix_scope(req.headers.get("X-LunaFlux-Cache-Scope"), dedicated)
          } else {
            None
          }
          let session = turn_session(
            scope,
            req.headers.get("X-LunaFlux-Session"),
          )
          let chat = if scope is Some(_) {
            {
              ..chat,
              cache_prompt: Some(
                chat.cache_prompt.unwrap_or(true) && ids.length() > CHUNK,
              ),
              prompt_cache_key: None,
            }
          } else {
            chat
          }
          let user_rows = chat.user_rows(ids)
          let boundary = if chat.cache_prompt == Some(true) &&
            images.is_empty() &&
            !plan.closed {
            boundary_for(
              scope,
              req.headers.get("X-LunaFlux-Template"),
              ids,
              template_end.val,
              user_start.val,
            )
          } else {
            None
          }
          if estimate {
            // Images need device embeddings to establish cache identity.
            // An unverified match never counts as a restored checkpoint.
            let cached = if images.is_empty() &&
              chat.cache_prompt == Some(true) &&
              scope is Some(owner) &&
              g.book is Some(book) &&
              best_match(book, owner, ids, [], boundary, @env.now())
              is Some((_, _, rows)) {
              rows
            } else {
              0
            }
            let snapshot = gate.capacity(
              g.prefill,
              g.share.active,
              limit,
              identified.val,
            )
            if snapshot is Object(fields) {
              if boundary is Some(b) && cached < b.rows {
                fields["cold_prefix"] = Json(b.reference)
              }
              fields["prompt_tokens"] = Json(ids.length())
              fields["cached_tokens"] = Json(cached)
              fields["uncached_tokens"] = Json(ids.length() - cached)
              fields["user_tokens"] = Json(user_rows)
              fields["output_budget"] = Json(chat.budget())
            }
            reply(c, 200, snapshot)
            return
          }
          let arrival = Arrival::new(
            ids.length(),
            user_rows,
            session,
            output=chat.budget(),
          )
          let stream = chat.stream.unwrap_or(false)
          let final_frame = {
            let immediate = credential is Some(_) &&
              req.headers.get("X-LunaFlux-Admission") == Some("immediate")
            guard gate.enter(arrival, immediate~) else {
              reply(c, 503, { "error": "busy" })
              return
            }
            defer gate.leave(arrival)
            let held = !arrival.ready
            if held {
              gate.wait(arrival, c, stream)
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
            try {
              defer slots.release(lane)
              // The gate permits one physical lane per identified session.
              // Count only after slot acquisition, including during decode.
              if session is Some(_) {
                identified.val += 1
              }
              defer (if session is Some(_) { identified.val -= 1 })
              if stream && !held {
                open_stream(c)
              }
              println(
                "admit lane=\{lane} active=\{slots.in_use()} bytes=\{b.length()} reads=\{reads} receive_ms=\{received - started} prepare_ms=\{@env.now() - received}",
              )
              g.prefill.disconnected[lane] = false
              @async.with_task_group(group => {
                group.spawn_bg(() => g.prefill.watch(lane, c), no_wait=true)
                generate(
                  g,
                  t,
                  spec,
                  c,
                  chat,
                  port,
                  ids,
                  images,
                  plan,
                  lane,
                  scope,
                  user_start.val,
                  boundary,
                  user_rows,
                  arrival,
                )
              })
            } catch {
              e => {
                println("generation failed: \{e}")
                if chat.stream.unwrap_or(false) || g.prefill.disconnected[lane] {
                  c.close()
                } else {
                  reply(c, 502, { "error": "inference failed" })
                }
                return
              }
            }
          }
          if stream {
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
