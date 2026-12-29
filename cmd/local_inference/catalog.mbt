///|
#derive(Eq)
priv enum Backend {
  Metal
  Cuda
  CudaSession
}

///|
priv struct Route {
  id : String
  backend : Backend
  port : Int32
  model : String
  apis : Array[String]
  mut active : Int32
  mut completed : Int64
  mut verified : Bool
}

///|
priv struct Catalog {
  port : Int32
  routes : Map[String, Route]
}

///|
fn Route::origin(self : Route) -> String {
  "http://127.0.0.1:\{self.port}"
}

///|
fn Route::description(self : Route) -> Json {
  let backend = match self.backend {
    Metal => "metal"
    Cuda => "cuda"
    CudaSession => "cuda-session"
  }
  {
    "id": self.id,
    "object": "model",
    "owned_by": "lunaflux",
    "backend": backend,
    "apis": self.apis,
    "active": self.active,
    "completed": self.completed.to_double(),
  }
}

///|
fn Catalog::models(self : Catalog) -> Json {
  { "object": "list", "data": [ for _, r in self.routes => r.description() ] }
}

///|
fn parse_catalog(value : Json) -> Catalog raise {
  guard value
    is { "version": 1, "port": Number(port, ..), "routes": Array(entries), .. } &&
    value is Object(fields) &&
    fields.length() == 3 &&
    port >= 1 &&
    port <= 65535 &&
    port.to_int().to_double() == port &&
    entries.length() > 0 &&
    entries.length() <= 32 else {
    fail("Invalid v1 local inference configuration")
  }
  let routes = Map([])
  for entry in entries {
    guard entry
      is {
        "id": String(id),
        "backend": String(kind),
        "port": Number(worker, ..),
        "model": String(model),
        "apis": Array(names),
        ..
      } &&
      entry is Object(fields) &&
      fields.length() == 5 &&
      !id.is_blank() &&
      id.length() <= 128 &&
      !model.is_blank() &&
      model.length() <= 256 &&
      !model.contains("\r") &&
      !model.contains("\n") &&
      worker >= 1 &&
      worker <= 65535 &&
      worker.to_int().to_double() == worker &&
      worker != port &&
      !routes.contains(id) &&
      !names.is_empty() else {
      fail("Invalid local model or duplicate alias")
    }
    let backend : Backend = match kind {
      "metal" => Metal
      "cuda" => Cuda
      "cuda-session" => CudaSession
      _ => fail("Unknown local inference backend")
    }
    let apis = []
    for name in names {
      guard name is String(api) &&
        api is ("chat" | "responses" | "transcription") &&
        (backend != CudaSession || api == "chat") &&
        !apis.contains(api) else {
        fail("Unsupported local worker API")
      }
      apis.push(api)
    }
    routes[id] = {
      id,
      backend,
      port: worker.to_int(),
      model,
      apis,
      active: 0,
      completed: 0L,
      verified: false,
    }
  }
  { port: port.to_int(), routes, }
}
