///|
async fn main {
  guard @env.args() is [_, path] else {
    fail("Usage: local_inference CONFIG.json")
  }
  let catalog = parse_catalog(@fs.read_file(path).json())
  let server = @http.Server(@socket.Addr::parse("127.0.0.1:\{catalog.port}"))
  println(
    "LunaFlux local inference: \{catalog.routes.length()} models on 127.0.0.1:\{catalog.port}",
  )
  serve(catalog, server)
}

///|
async fn read_bounded(reader : &@io.Reader, limit : Int32) -> Bytes {
  let buf = Buffer()
  while reader.read_some(max_len=16384) is Some(chunk) {
    guard buf.length() + chunk.length() <= limit else { raise Reject(413) }
    buf.write_bytesview(chunk)
  }
  buf.to_bytes()
}

///|
async fn Route::probe(self : Route) -> Bool {
  match self.backend {
    CudaSession => {
      // Chat-only listeners have no control request. Do not submit a paid turn.
      let tcp = @socket.Tcp::connect(
        @socket.Addr::parse("127.0.0.1:\{self.port}"),
      )
      tcp.close()
      true
    }
    Cuda | Metal => {
      let client = @http.Client(self.origin())
      defer client.close()
      if self.backend == Cuda {
        return client.get("/readyz").code == 200
      }
      guard client.get("/v1/models").code == 200 &&
        @json.parse(@utf8.decode(read_bounded(client, 65536)))
        is { "data": Array(data), .. } else {
        return false
      }
      data.any(item => {
        guard item is { "id": String(id), .. } && id == self.model else {
          return false
        }
        if self.apis.contains("transcription") {
          item
          is { "architecture": { "input_modalities": Array(inputs), .. }, .. } &&
          inputs.any(input => input is "audio")
        } else {
          true
        }
      })
    }
  }
}

///|
async fn readiness(catalog : Catalog) -> (Int32, Json) {
  let results : Map[String, Json] = Map([])
  let mut ready = true
  for id, route in catalog.routes {
    let ok = @async.with_timeout_opt(1000, () => route.probe()) catch {
      e => if @async.is_being_cancelled() { raise e } else { None }
    }
    route.verified = ok == Some(true)
    if !route.verified {
      ready = false
    }
    results[id] = if ok != Some(true) {
      "unavailable"
    } else if route.backend == CudaSession {
      "connected"
    } else {
      "ready"
    }
  }
  (if ready { 200 } else { 503 }, Json::object(results))
}
