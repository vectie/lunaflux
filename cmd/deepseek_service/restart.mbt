///|
/// LFV5 authenticates model inputs at load. Invalidate stored pages on
/// checkpoint, tokenizer, AOT kernel, rank or cache-layout changes.
fn recovery_domain(
  files : Map[String, Entry],
  cubin : String,
  width : Int32,
  rank : Int32,
) -> Bytes {
  if @env.get_env_var("LUNACAKE_KV_RUNTIME") is None {
    return b""
  }
  let names = files.keys().to_array()
  names.sort()
  let b = StringBuilder()
  b.write_string("LFV5/KV2/\{cubin}/\{width}/\{rank}/\{CHUNK}\n")
  for name in names {
    let f = files[name]
    b.write_string("\{name}/\{f.sha256}/\{f.size}\n")
  }
  Bytes::from_array(@crypto.sha256(@utf8.encode(b.to_string()))[:])
}

///|
/// The grant is one digest and a small lease, independent of prompt length.
/// Bound peer framing and startup allocation by the provider's page size.
const GRANT_PAGE = 65536

///|
fn GPU::retain(g : GPU, id : Int32, grant : Bytes) -> Unit {
  if grant.is_empty() || g.recovery.is_empty() {
    return
  }
  if !g.tier.unwrap().retain(id, g.recovery + grant) {
    println("KV checkpoint remains process-local")
  }
}

///|
fn GPU::forget(g : GPU, id : Int32) -> Unit {
  g.tier.unwrap().forget(id)
  if !g.recovery.is_empty() {
    @tier.discard(id)
  }
}

///|
async fn GPU::local_grants(g : GPU) -> Map[Int32, Bytes] {
  let grants = Map([])
  guard !g.recovery.is_empty() &&
    g.tier is Some(pool) &&
    @env.get_env_var("LUNACAKE_KV_DIRECTORY") is Some(dir) &&
    @env.get_env_var("LUNACAKE_KV_RUNTIME") is Some(ram) else {
    return grants
  }
  let ids = Set([])
  for path in [dir, ram] {
    let names = @fs.readdir(path) catch { _ => continue }
    for name in names {
      if name.has_prefix("lckv2-") {
        let id = @string.parse_int(name[6:]) catch { _ => continue }
        if id > 0 && name == "lckv2-\{id}" {
          ids.insert(id)
        }
      }
    }
  }
  for id in ids {
    if pool.inspect(id, GRANT_PAGE) is Some(data) &&
      data.length() > g.recovery.length() &&
      data[:g.recovery.length()].to_owned() == g.recovery {
      grants[id] = data[g.recovery.length():].to_owned()
    } else {
      g.forget(id)
    }
  }
  grants
}

///|
fn fingerprint(data : Bytes) -> Bytes {
  Bytes::from_array(@crypto.sha256(data)[:])
}

///|
/// Only the intersection becomes eligible for START. A lost rank, partial
/// SEAL or missing key is a cache miss, never a half-restored request.
async fn GPU::resume_prefixes(g : GPU, c : @socket.Tcp) -> Unit {
  if g.tier is None {
    return
  }
  let begin = @env.now()
  let available = g.local_grants()
  let count = available.length()
  let mut kept = 0
  if g.book is Some(book) {
    let ids = available.keys().to_array()
    // Parent ids always precede descendants.
    ids.sort()
    for id in ids {
      let data = available[id]
      let b = @buffer.Buffer()
      b.write_int_le(id)
      b.write_bytesview(fingerprint(data))
      c.write(b.to_bytes())
      let ok = c.read_exactly(2) == b"OK" &&
        book.recover(id, data, INPUT_LIMIT, CHUNK, @env.now(), indexed=true)
      if ok {
        kept += 1
      } else {
        g.forget(id)
      }
      c.write(if ok { b"OK" } else { b"NO" })
    }
    c.write(b"\x00\x00\x00\x00")
    guard c.read_exactly(2) == b"OK" else { fail("KV restart peer") }
  } else {
    while true {
      let id = le(c.read_exactly(4), 0)
      if id == 0 {
        break
      }
      let key = c.read_exactly(32)
      let ok = available.get(id) is Some(data) && fingerprint(data) == key
      c.write(if ok { b"OK" } else { b"NO" })
      if c.read_exactly(2) == b"OK" && ok {
        kept += 1
        available.remove(id)
      }
    }
    for id, _ in available {
      g.forget(id)
    }
    c.write(b"OK")
  }
  println(
    "KV restart rank=\{g.tp} available=\{count} indexed=\{kept} elapsed_ms=\{@env.now()-begin}",
  )
}
