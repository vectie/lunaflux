///|
async test "local listener isolates aliases, forwards bearer and supports SSE before EOF" {
  @async.with_timeout(5000, () => {
    @async.with_task_group() <| group => {
      let proxy = @http.Server(@socket.Addr::parse("127.0.0.1:0"))
      let worker = @http.Server(@socket.Addr::parse("127.0.0.1:0"))
      let catalog = test_catalog(proxy.addr.port(), worker.addr.port())
      let url = "http://127.0.0.1:\{proxy.addr.port()}"
      let release = Ref(false)
      group.spawn_bg(no_wait=true, () => {
        worker.run_forever(allow_failure=true) <| ((req, _, conn) => {
          if req.path == "/v1/models" {
            respond(conn, 200, {
              "data": [
                {
                  "id": "speech",
                  "architecture": { "input_modalities": ["audio"] },
                },
              ],
            })
          } else if req.path == "/readyz" {
            respond(conn, 200, { "ready": true })
          } else if req.headers.get("Authorization") != Some("Bearer fixture") {
            respond(conn, 401, { "error": "private detail" })
          } else if conn.read_all().json()
            is { "model": "model-x", "stream": true, .. } {
            conn.send_response(200, "OK", extra_headers={
              "Content-Type": "text/event-stream",
            })
            conn.write("data: first\n\n")
            conn.flush()
            while !release.val {
              @async.sleep(2)
            }
            conn.write("data: [DONE]\n\n")
          } else {
            respond(conn, 400, { "error": "unexpected payload" })
          }
        })
      })
      group.spawn_bg(no_wait=true, () => serve(catalog, proxy))
      let health = @http.Client(url)
      defer health.close()
      assert_eq(health.get("/readyz").code, 200)
      assert_true(
        health.read_all().json()
        is {
          "chat": "connected",
          "vision": "ready",
          "transcription": "ready",
          ..
        },
      )
      let list = @http.Client(url)
      defer list.close()
      assert_eq(list.get("/v1/models").code, 200)
      assert_true(list.read_all().json() is { "data": [_, _, _], .. })
      for
        (id, status) in [
          ("unknown", 404),
          ("transcription", 400),
          ("chat", 401),
        ] {
        let client = @http.Client(url)
        defer client.close()
        let body : Json = { "model": id, "stream": true }
        let result = client.post("/v1/chat/completions", body.stringify(), extra_headers={
          "Content-Type": "application/json",
        })
        assert_eq(result.code, status)
        assert_false(client.read_all().text().contains("private detail"))
      }
      let client = @http.Client(url)
      defer client.close()
      let response = client.post(
        "/v1/chat/completions",
        "{\"model\":\"chat\",\"stream\":true}",
        extra_headers={
          "Content-Type": "application/json",
          "Authorization": "Bearer fixture",
        },
      )
      assert_eq(response.code, 200)
      assert_eq(client.read_exactly(13), b"data: first\n\n")
      release.val = true
      assert_eq(client.read_all().text(), "data: [DONE]\n\n")
      assert_eq(catalog.routes["chat"].completed, 1L)
      assert_eq(catalog.routes["chat"].active, 0)
    }
  })
}

///|
async test "an incorrect or warming Metal worker receives no audio, recovery needs no restart" {
  @async.with_timeout(5000, () => {
    @async.with_task_group() <| group => {
      let proxy = @http.Server(@socket.Addr::parse("127.0.0.1:0"))
      let worker = @http.Server(@socket.Addr::parse("127.0.0.1:0"))
      let catalog = test_catalog(proxy.addr.port(), worker.addr.port())
      let correct = Ref(false)
      let calls = Ref(0)
      group.spawn_bg(no_wait=true, () => {
        worker.run_forever(allow_failure=true) <| ((req, _, conn) => {
          if req.path == "/v1/models" {
            let id = if correct.val { "speech" } else { "unrelated" }
            respond(conn, 200, {
              "data": [
                { "id": id, "architecture": { "input_modalities": ["audio"] } },
              ],
            })
          } else {
            calls.val += 1
            let body = read_bounded(conn, 2048)
            if body.find(b"\r\n\r\nspeech\r\n") is Some(_) {
              respond(conn, 200, { "text": "ok" })
            } else {
              respond(conn, 400, { "error": "missing model" })
            }
          }
        })
      })
      group.spawn_bg(no_wait=true, () => serve(catalog, proxy))
      for status in [503, 200] {
        let client = @http.Client("http://127.0.0.1:\{proxy.addr.port()}")
        defer client.close()
        let res = client.post(
          "/v1/audio/transcriptions",
          b"--abc\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\ntranscription\r\n--abc\r\nContent-Disposition: form-data; name=\"file\"\r\n\r\n\x00\xff\r\n--abc--\r\n",
          extra_headers={ "Content-Type": "multipart/form-data; boundary=abc" },
        )
        assert_eq(res.code, status)
        assert_eq(calls.val, if correct.val { 1 } else { 0 })
        assert_eq(catalog.routes["transcription"].active, 0)
        correct.val = true
      }
    }
  })
}
