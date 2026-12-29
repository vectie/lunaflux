///|
async fn respond(
  conn : @http.ServerConnection,
  status : Int32,
  body : Json,
) -> Unit {
  conn.send_response(status, if status == 200 { "OK" } else { "Error" }, extra_headers={
    "Content-Type": "application/json",
    "Connection": "close",
  })
  conn.write(body.stringify())
}

///|
async fn forward(
  catalog : Catalog,
  request : @http.Request,
  conn : @http.ServerConnection,
  started : Ref[Bool],
) -> Unit {
  let raw = read_bounded(conn, 4194304)
  let (route, body, mime) = route_request(
    catalog,
    request.path,
    request.headers.get("Content-Type").unwrap_or(""),
    raw,
  )
  guard route.active < 4 else { raise Reject(429) }
  route.active += 1
  defer {
    route.active -= 1
  }
  // Metal workers can come up after the listener at login. Verify once on
  // admission, then recheck after worker failures or explicit readiness probes.
  if route.backend == Metal && !route.verified {
    guard @async.with_timeout_opt(1500, () => route.probe()) == Some(true) else {
      raise Reject(503)
    }
    route.verified = true
  }
  let headers : @http.Headers = {
    "Content-Type": mime,
    "Content-Length": body.length().to_string(),
  }
  if request.headers.get("Authorization") is Some(value) {
    guard value.has_prefix("Bearer ") else { raise Reject(401) }
    headers["Authorization"] = value
  }
  errdefer {
    route.verified = false
  }
  let client = @http.Client(route.origin())
  defer client.close()
  let reply = client.post(request.path, body, extra_headers=headers)
  guard reply.code == 200 else {
    raise Reject(
      if reply.code >= 400 && reply.code <= 599 {
        reply.code
      } else {
        502
      },
    )
  }
  let streaming = reply.headers
    .get("Content-Type")
    .unwrap_or("")
    .has_prefix("text/event-stream")
  let result = if streaming {
    b""
  } else {
    let bytes = read_bounded(client, 4194304) catch { _ => raise Reject(502) }
    let _ = @json.parse(@utf8.decode(bytes)) catch { _ => raise Reject(502) }
    bytes
  }
  started.val = true
  conn.send_response(200, "OK", extra_headers={
    "Content-Type": if streaming {
      "text/event-stream"
    } else {
      "application/json"
    },
    "Cache-Control": "no-store",
    "Connection": "close",
  })
  if streaming {
    while client.read_some(max_len=16384) is Some(chunk) {
      conn.write(chunk)
      conn.flush()
    }
  } else {
    conn.write(result)
  }
  route.completed += 1L
}

///|
async fn serve(catalog : Catalog, server : @http.Server) -> Unit {
  server.run_forever(max_connections=32, allow_failure=true) <| ((req, _, conn) => {
    defer conn.close()
    let started = Ref(false)
    @async.with_timeout(120000, () => {
      // Native clients only. Do not let unrelated web origins invoke local models.
      guard !req.headers.contains("Origin") else { raise Reject(403) }
      match (req.meth, req.path) {
        (Get, "/healthz") => respond(conn, 200, { "status": "ok" })
        (Get, "/v1/models") => respond(conn, 200, catalog.models())
        (Get, "/readyz") => {
          let (code, result) = readiness(catalog)
          respond(conn, code, result)
        }
        (Post, _) => forward(catalog, req, conn, started)
        _ => raise Reject(404)
      }
    }) catch {
      e => {
        if started.val || @async.is_being_cancelled() {
          raise e
        }
        let status = match e {
          Reject(code) => code
          @async.TimeoutError => 504
          _ => 502
        }
        respond(conn, status, {
          "error": {
            "code": status,
            "message": "Local inference request failed",
          },
        })
      }
    }
    conn.end_response()
  })
}
