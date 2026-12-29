///|
priv suberror Reject {
  Reject(Int32)
}

///|
fn Catalog::resolve(self : Catalog, id : String, api : String) -> Route raise {
  guard self.routes.get(id) is Some(route) else { raise Reject(404) }
  guard route.apis.contains(api) else { raise Reject(400) }
  route
}

///|
fn route_request(
  catalog : Catalog,
  path : String,
  content_type : String,
  raw : Bytes,
) -> (Route, Bytes, String) raise {
  let api = match path {
    "/v1/audio/transcriptions" => return multipart(catalog, content_type, raw)
    "/v1/chat/completions" => "chat"
    "/v1/responses" => "responses"
    _ => raise Reject(404)
  }
  guard content_type.split(";").next() == Some("application/json") else {
    raise Reject(415)
  }
  let body = @json.parse(@utf8.decode(raw)) catch { _ => raise Reject(400) }
  guard body is Object(fields) && fields.get("model") is Some(String(id)) else {
    raise Reject(400)
  }
  let route = catalog.resolve(id, api)
  fields["model"] = Json(route.model)
  (route, @utf8.encode(body.stringify()), "application/json")
}

///|
/// Walk MIME boundaries as bytes; the file may contain invalid UTF-8 or
/// model-like strings. Replace only the model field, never the recording.
fn multipart(
  catalog : Catalog,
  content_type : String,
  raw : Bytes,
) -> (Route, Bytes, String) raise {
  guard content_type.strip_prefix("multipart/form-data;") is Some(params) &&
    params.trim().strip_prefix("boundary=") is Some(value) else {
    raise Reject(415)
  }
  let boundary = value.trim(chars="\"")
  guard boundary.length() > 0 && boundary.length() <= 70 else {
    raise Reject(400)
  }
  let first = @utf8.encode("--\{boundary}")
  let marker = @utf8.encode("\r\n--\{boundary}")
  guard raw.has_prefix(first) else { raise Reject(400) }
  let mut pos = first.length()
  let mut field = None
  let mut file = false
  let mut count = 0
  while raw[pos:].has_prefix(b"\r\n") {
    count += 1
    pos += 2
    guard count <= 16 && raw[pos:].find(b"\r\n\r\n") is Some(n) && n <= 4096 else {
      raise Reject(400)
    }
    let head = @utf8.decode(raw[pos:pos + n]) catch { _ => raise Reject(400) }
    pos += n + 4
    guard raw[pos:].find(marker) is Some(size) else { raise Reject(400) }
    let part = head
      .split("\r\n")
      .filter(line => line.to_lower().has_prefix("content-disposition:"))
      .next()
    guard part is Some(disposition) else { raise Reject(400) }
    let names = disposition
      .split(";")
      .map(s => s.trim().to_owned())
      .filter(s => s.has_prefix("name="))
      .to_array()
    guard names is [name] else { raise Reject(400) }
    match name {
      "name=\"model\"" => {
        guard field is None && size <= 512 else { raise Reject(400) }
        field = Some((pos, pos + size))
      }
      "name=\"file\"" => {
        guard !file && size > 0 else { raise Reject(400) }
        file = true
      }
      _ => ()
    }
    pos += size + marker.length()
  }
  guard file &&
    field is Some((start, end)) &&
    (raw[pos:] == b"--\r\n"[:] || raw[pos:] == b"--"[:]) else {
    raise Reject(400)
  }
  let id = @utf8.decode(raw[start:end]) catch { _ => raise Reject(400) }
  let route = catalog.resolve(id, "transcription")
  let out = Buffer(capacity=raw.length() + 256)
  out.write_bytesview(raw[:start])
  out.write_bytesview(@utf8.encode(route.model))
  out.write_bytesview(raw[end:])
  (route, out.to_bytes(), content_type)
}
