///|
const MODEL = "deepseek-v4.1-flash-1214"

///|
#derive(FromJson)
priv struct Message {
  role : String
  content : String
}

///|
#derive(FromJson)
priv struct Chat {
  model : String
  messages : Array[Message]
  max_tokens : Int32?
  max_completion_tokens : Int32?
  stream : Bool?
}

///|
fn encode(
  spec : @tokenizer.TokenizerSpec,
  messages : Array[Message],
) -> Array[Int32] raise {
  guard messages.length() > 0 && messages[messages.length() - 1].role == "user" else {
    fail("expected last user message")
  }
  let ids = [0]
  let mut answer = false
  for i, msg in messages {
    match msg.role {
      "system" if i == 0 => ()
      "user" if !answer => {
        ids.push(128803)
        answer = true
      }
      "assistant" if answer => {
        ids.push(128804)
        ids.push(128822)
        answer = false
      }
      _ => fail("unsupported role or turn order")
    }
    let result = spec.encode_text(
      msg.content,
      special_policy=AsOrdinary,
      output_limit=512,
      truncation=RejectOverflow,
    )
    for t in result.token_ids {
      ids.push(t)
    }
    if msg.role == "assistant" {
      ids.push(1)
    }
  }
  ids.push(128804)
  ids.push(128822)
  guard ids.length() < 512 else { fail("prompt exceeds 512-token context") }
  ids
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
) -> Unit {
  let peer = @socket.Tcp::connect(@socket.Addr::parse("127.0.0.1:" + port))
  defer peer.close()
  let stream = chat.stream.unwrap_or(false)
  let start = @env.now()
  let req = "chatcmpl-\{start}"
  let created = (start / 1000UL).to_int()
  let limit = chat.max_completion_tokens
    .unwrap_or(chat.max_tokens.unwrap_or(128))
    .min(512 - ids.length())
  if stream {
    c.send_response(200, "OK", extra_headers={
      "Content-Type": "text/event-stream",
      "Cache-Control": "no-cache",
    })
    c.flush()
  }
  let history = []
  let mut token = 0
  for id in ids {
    history.push(id)
    token = advance(g, t, peer, history)
  }
  let first = @env.now()
  let output = []
  let mut pending = []
  let mut reason = "length"
  while output.length() < limit {
    if token == 1 {
      reason = "stop"
      break
    }
    output.push(token)
    if stream {
      pending.push(token)
      let part = spec.decode_bytes(pending[:], special_policy=Skip)
      if (Some(@utf8.decode(part)) catch { _ => None }) is Some(text) {
        let data : Json = {
          "id": req,
          "created": created,
          "object": "chat.completion.chunk",
          "model": chat.model,
          "choices": [
            {
              "index": 0,
              "delta": { "role": "assistant", "content": text },
              "finish_reason": Json::null(),
            },
          ],
        }
        c.write("data: " + data.stringify() + "\n\n")
        c.flush()
        pending = []
      }
    }
    if output.length() == limit {
      break
    }
    history.push(token)
    token = advance(g, t, peer, history)
  }
  let usage : Json = {
    "prompt_tokens": ids.length(),
    "completion_tokens": output.length(),
    "total_tokens": ids.length() + output.length(),
  }
  println(
    "prompt=\{ids.length()} completion=\{output.length()} first_ms=\{first-start} total_ms=\{@env.now()-start}",
  )
  if stream {
    let data : Json = {
      "id": req,
      "created": created,
      "object": "chat.completion.chunk",
      "model": chat.model,
      "choices": [{ "index": 0, "delta": {}, "finish_reason": reason }],
      "usage": usage,
    }
    c.write("data: " + data.stringify() + "\n\ndata: [DONE]\n\n")
    c.end_response()
  } else {
    let text = @utf8.decode_lossy(
      spec.decode_bytes(output[:], special_policy=Skip),
    )
    reply(c, 200, {
      "id": req,
      "created": created,
      "object": "chat.completion",
      "model": chat.model,
      "choices": [
        {
          "index": 0,
          "message": { "role": "assistant", "content": text },
          "finish_reason": reason,
        },
      ],
      "usage": usage,
    })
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
  let mut busy = false
  println("first-stage ready")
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
                "max_model_len": 512,
              },
            ],
          })
        (Post, "/v1/chat/completions") => {
          let b = @buffer.Buffer()
          while body.read_some(max_len=8192) is Some(part) {
            if b.length() + part.length() > 65536 {
              reply(c, 413, { "error": "request too large" })
              return
            }
            b.write_bytesview(part)
          }
          let chat : Chat = @json.from_json(
            @json.parse(@utf8.decode(b.to_bytes())),
          ) catch {
            _ => {
              reply(c, 400, { "error": "invalid chat request" })
              return
            }
          }
          if chat.model != MODEL {
            reply(c, 404, { "error": "unknown model" })
            return
          }
          if chat.max_completion_tokens.unwrap_or(chat.max_tokens.unwrap_or(1)) <
            1 {
            reply(c, 400, { "error": "invalid max_tokens" })
            return
          }
          let ids = encode(spec, chat.messages) catch {
            _ => {
              reply(c, 400, { "error": "expected text turns within 512 tokens" })
              return
            }
          }
          if busy {
            reply(c, 503, { "error": "busy" })
            return
          }
          busy = true
          defer {
            busy = false
          }
          generate(g, t, spec, c, chat, port, ids) catch {
            e => {
              println("generation failed: \{e}")
              if chat.stream.unwrap_or(false) {
                c.close()
              } else {
                reply(c, 502, { "error": "inference failed" })
              }
            }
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
