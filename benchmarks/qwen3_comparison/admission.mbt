///|
fn sha256(data : Bytes) -> String raise {
  let digest = @sha.CanonicalSha256::new()
  guard digest.update_bytes(data[:]) else { fail("SHA-256 input too large") }
  digest.finalize_hex()
}

///|
fn valid_sha(s : String) -> Bool {
  s.length() == 64 &&
  s.iter().all(ch => (ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f'))
}

///|
async fn regular(path : String) -> Unit {
  guard path.has_prefix("/") &&
    @fs.realpath(path) == path &&
    @fs.kind(path, follow_symlink=false) is Regular else {
    fail("expected a canonical absolute regular file")
  }
}

///|
async fn directory(path : String) -> Unit {
  guard path.has_prefix("/") &&
    path != "/" &&
    @fs.realpath(path) == path &&
    @fs.kind(path, follow_symlink=false) is Directory else {
    fail("expected a canonical absolute directory")
  }
}

///|
async fn read_document(path : String, limit~ : Int32 = 16777216) -> Bytes {
  regular(path)
  let file = @fs.open(path, mode=ReadOnly)
  defer file.close()
  guard file.size() > 0L && file.size() <= limit.to_int64() else {
    fail("empty or oversized document")
  }
  file.read_exactly_at(file.size().to_int(), position=0L)
}

///|
async fn pinned(argument : String) -> Bytes {
  guard argument.split("#sha256=").to_array() is [path, digest] &&
    valid_sha(digest.to_owned()) else {
    fail("expected PATH#sha256=HEX")
  }
  let data = read_document(path.to_owned())
  guard sha256(data) == digest.to_owned() else {
    fail("document identity mismatch")
  }
  data
}

///|
async fn verify_file(path : String, expected : String) -> Unit {
  regular(path)
  let digest = @sha.CanonicalSha256::new()
  let file = @fs.open(path, mode=ReadOnly)
  defer file.close()
  let size = file.size()
  let mut pos = 0L
  while pos < size {
    let chunk = file.read_exactly_at(
      Int64::min(size - pos, 4194304L).to_int(),
      position=pos,
    )
    guard digest.update_bytes(chunk[:]) else { fail("model file too large") }
    pos += chunk.length().to_int64()
  }
  guard file.size() == size && digest.finalize_hex() == expected else {
    fail("source model file identity mismatch")
  }
}

///|
fn safe_relative(path : String) -> Bool {
  path
  .iter()
  .all(c => {
    (c >= 'a' && c <= 'z') ||
    (c >= 'A' && c <= 'Z') ||
    (c >= '0' && c <= '9') ||
    c == '-' ||
    c == '.' ||
    c == '_' ||
    c == '/'
  }) &&
  path.split("/").all(part => part != "" && part != "." && part != "..")
}

///|
fn inventory_entries(document : String) -> Map[String, String] raise {
  guard !document.is_empty() && document.has_suffix("\n") else {
    fail("inventory must end in LF")
  }
  let entries : Map[String, String] = Map([])
  let mut previous = ""
  for line in document[:document.length() - 1].split("\n") {
    guard line.split("  ").to_array() is [digest, name] &&
      valid_sha(digest.to_owned()) &&
      safe_relative(name.to_owned()) &&
      name.to_owned() > previous else {
      fail("invalid, duplicate or unsorted inventory entry")
    }
    previous = name.to_owned()
    entries[previous] = digest.to_owned()
  }
  entries
}

///|
async fn inventory(root : String, path : String, digest : String) -> Unit {
  directory(root)
  guard valid_sha(digest) && !path.has_prefix(root + "/") else {
    fail("expected a pinned inventory outside the model root")
  }
  let payload = read_document(path)
  guard sha256(payload) == digest else { fail("inventory identity mismatch") }
  let pending = inventory_entries(@utf8.decode(payload))
  let dirs = [""]
  while dirs.pop() is Some(prefix) {
    for
      name in @fs.readdir(
        root + "/" + prefix,
        include_hidden=true,
        include_special=false,
      ) {
      let relative = prefix + name
      let target = root + "/" + relative
      match @fs.kind(target, follow_symlink=false) {
        Directory => dirs.push(relative + "/")
        Regular => {
          guard pending.get(relative) is Some(expected) else {
            fail("unexpected file in model")
          }
          verify_file(target, expected)
          pending.remove(relative)
        }
        _ => fail("link or special file in model")
      }
    }
  }
  guard pending.is_empty() else { fail("declared model file missing") }
}

///|
fn validate_receipt(root : String, document : String) -> Unit raise {
  let keys = [
    "campaign_sha256", "chat_template_sha256", "config_sha256", "model_content_sha256",
    "model_root", "schema", "source_model_inventory", "source_model_inventory_sha256",
    "tokenizer_config_sha256", "tokenizer_json_sha256",
  ]
  guard @json.parse(document) is Object(fields) &&
    fields.length() == keys.length() else {
    fail("invalid model admission fields")
  }
  let canonical : Map[String, Json] = Map([])
  for key in keys {
    guard fields.get(key) is Some(String(value)) else {
      fail("missing string field " + key)
    }
    guard (match key {
      "model_root" => value == root
      "schema" => value == "lunaflux.qwen3-model-admission.v1"
      "source_model_inventory" =>
        value.has_prefix("/") && !value.has_prefix(root + "/")
      _ => valid_sha(value)
    }) else {
      fail("model admission mismatch in " + key)
    }
    canonical[key] = Json(value)
  }
  guard Json(canonical).stringify(escape_slash=false) + "\n" == document else {
    fail("noncanonical model admission receipt")
  }
}

///|
async fn admission(root : String, argument : String) -> Unit {
  directory(root)
  validate_receipt(root, @utf8.decode(pinned(argument)))
}
