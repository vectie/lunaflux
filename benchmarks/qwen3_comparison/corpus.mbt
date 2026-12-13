///|
/// Qwen/Qwen3-0.6B c1899de289a04d12100db370d81485cdf75e47ca.
/// Only the string-message, no-tool, add-generation-prompt profile is admitted.
const CHAT_TEMPLATE : String = "a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8"

///|
fn trim_newlines(s : StringView, both~ : Bool = false) -> String {
  let mut start = 0
  let mut end = s.length()
  while start < end && s[start] == 10 {
    start += 1
  }
  while both && end > start && s[end - 1] == 10 {
    end -= 1
  }
  s[start:end].to_owned()
}

///|
fn chat(messages : Array[Json]) -> Array[String] raise {
  guard !messages.is_empty() else { fail("empty Qwen3 chat") }
  let mut last_query = messages.length() - 1
  for i, msg in messages {
    guard msg is Object(fields) &&
      fields.length() == 2 &&
      msg is { "role": String(role), "content": String(text), .. } &&
      (role == "user" || role == "system" || role == "assistant") else {
      fail("expected text-only chat messages")
    }
    if role == "user" &&
      !(text.has_prefix("<tool_response>") &&
      text.has_suffix("</tool_response>")) {
      last_query = i
    }
  }
  let parts = []
  for i, msg in messages {
    guard msg is { "role": String(role), "content": String(text), .. } else {
      fail("invalid message")
    }
    let mut content = text
    if role == "assistant" {
      let mut thought = ""
      let fragments = text.split("</think>").to_array()
      if fragments.length() > 1 {
        let first = fragments[0].split("<think>").to_array()
        thought = trim_newlines(first[first.length() - 1], both=true)
        content = trim_newlines(fragments[fragments.length() - 1])
      }
      if i > last_query && (i == messages.length() - 1 || !thought.is_empty()) {
        content = "<think>\n" +
          thought +
          "\n</think>\n\n" +
          trim_newlines(content[:])
      }
    }
    parts.push(role + "\n" + content)
  }
  parts
}

///|
fn render(parts : Array[String]) -> String {
  "<|im_start|>" +
  parts.join("<|im_end|>\n<|im_start|>") +
  "<|im_end|>\n<|im_start|>assistant\n"
}

///|
fn encode(spec : @tokenizer.TokenizerSpec, text : String) -> Array[Int32] raise {
  let result = spec.encode_text(
    text,
    special_policy=Allow,
    output_limit=131072,
    truncation=RejectOverflow,
  )
  guard !result.truncated else { fail("chat exceeds token limit") }
  result.token_ids
}

///|
fn encode_chat(
  spec : @tokenizer.TokenizerSpec,
  parts : Array[String],
) -> (String, Array[Int32]) raise {
  let text = render(parts)
  let ids = encode(spec, text)
  // Independent construction of ChatML delimiters and per-message pieces.
  let direct = []
  for part in parts {
    direct.push(151644)
    direct.append(encode(spec, part))
    direct.append([151645, 198])
  }
  direct.push(151644)
  direct.append(encode(spec, "assistant\n"))
  guard direct == ids &&
    spec.decode_text(ids[:], special_policy=Preserve) == text else {
    fail("Qwen3 rendering and direct token assembly disagree")
  }
  (text, ids)
}

///|
fn identity(ids : Array[Int32]) -> String raise {
  sha256(@utf8.encode(Json(ids).stringify() + "\n"))
}

///|
fn rows_of(source : String) -> Array[Json] raise {
  let end = if source.has_suffix("\n") {
    source.length() - 1
  } else {
    source.length()
  }
  let rows = []
  let seen = Set([])
  let mut prefill = 0
  for line in source[:end].split("\n") {
    let row = @json.parse(line)
    guard row is { "case_id": String(id), "profile_class": String(profile), .. } &&
      !id.is_empty() &&
      !seen.contains(id) &&
      (profile == "prefill" || profile == "decode") else {
      fail("invalid case ID, duplicate case or unknown profile")
    }
    if profile == "prefill" {
      prefill += 1
    }
    seen.insert(id)
    rows.push(row)
  }
  guard prefill >= 32 && rows.length() - prefill >= 32 else {
    fail("at least 32 distinct rows per profile required")
  }
  rows
}

///|
fn workload(source : String) -> Unit raise {
  for row in rows_of(source) {
    guard row is Object(fields) &&
      fields.length() == 7 &&
      row
      is {
        "schema": "lunaflux.qwen3-tokenized-request.v1",
        "chat_render_sha256": String(render_digest),
        "input_token_ids": Array(tokens),
        "input_tokens": count,
        "input_token_ids_sha256": String(digest),
        ..
      } &&
      !tokens.is_empty() &&
      count == Json(tokens.length()) &&
      valid_sha(render_digest) &&
      identity(tokens.map(token_id)) == digest else {
      fail("invalid workload row, input token count or ID digest")
    }
  }
}

///|
async fn publish(output : String, data : String) -> Unit {
  guard output.has_prefix("/") && !@fs.exists(output) else {
    fail("expected a new absolute output file")
  }
  let name = output.split("/").to_array().last().unwrap().to_owned()
  guard !name.is_empty() else { fail("missing output file name") }
  let parent = output[:output.length() - name.length() - 1].to_owned()
  directory(parent)
  let stage = parent + "/." + name + ".partial"
  let file = @fs.open(
    stage,
    mode=WriteOnly,
    create_mode=CreateNew,
    permission=0o600,
  )
  defer file.close()
  errdefer @async.protect_from_cancel(() => {
    @fs.remove(stage, allow_missing=true)
  })
  file.write(data)
  file.sync()
  @fs.chmod(stage, 0o444)
  @fs.rename(stage, output, replace=false)
}

///|
async fn corpus(args : ArrayView[String]) -> Unit {
  let options : Map[String, String] = Map([])
  for i = 0; i < args.length(); i = i + 2 {
    guard i + 1 < args.length() && !options.contains(args[i]) else {
      fail("missing or repeated option")
    }
    options[args[i]] = args[i + 1]
  }
  guard options.length() == 7 &&
    options.get("--model-root") is Some(root) &&
    options.get("--config-sha256") is Some(model_sha) &&
    options.get("--tokenizer-json-sha256") is Some(vocab_sha) &&
    options.get("--tokenizer-config-sha256") is Some(config_sha) &&
    options.get("--chat-template-sha256") == Some(CHAT_TEMPLATE) &&
    options.get("--messages") is Some(messages) &&
    options.get("--output") is Some(output) else {
    fail("expected pinned Qwen3-0.6B corpus options")
  }
  directory(root)
  let model = read_document(root + "/config.json")
  let config = read_document(root + "/tokenizer_config.json")
  let vocab = read_document(root + "/tokenizer.json", limit=67108864)
  guard sha256(model) == model_sha &&
    sha256(config) == config_sha &&
    sha256(vocab) == vocab_sha &&
    @json.parse(@utf8.decode(model))
    is {
      "model_type": "qwen3",
      "hidden_size": 1024,
      "num_hidden_layers": 28,
      ..
    } &&
    @json.parse(@utf8.decode(config))
    is { "chat_template": String(template), .. } &&
    sha256(@utf8.encode(template)) == CHAT_TEMPLATE else {
    fail("Qwen3 assets or template identity mismatch")
  }
  let spec = @json_reader.parse_bytes(
    vocab[:],
    digest=@tokenizer.TokenizerDigest::parse(vocab_sha),
    limits={
      max_input_bytes: 524288,
      max_output_tokens: 131072,
      max_decoded_bytes: 524288,
      max_vocab_entries: 151669,
      max_merge_rules: 1000000,
      max_token_bytes: 4096,
      max_special_tokens: 64,
    },
    max_bytes=67108864,
    max_depth=64,
  )
  guard spec.vocab_size() == 151669 else { fail("wrong Qwen3 vocabulary") }
  let out = StringBuilder()
  for row in rows_of(@utf8.decode(pinned(messages))) {
    guard row is Object(fields) &&
      fields.length() == 4 &&
      row
      is {
        "schema": "lunaflux.qwen3-chat-case.v1",
        "case_id": String(id),
        "messages": Array(chats),
        "profile_class": String(profile),
        ..
      } else {
      fail("expected exact chat fields")
    }
    let (text, ids) = encode_chat(spec, chat(chats))
    let record : Json = {
      "case_id": id,
      "chat_render_sha256": sha256(@utf8.encode(text)),
      "input_token_ids": Json(ids),
      "input_token_ids_sha256": identity(ids),
      "input_tokens": ids.length(),
      "profile_class": profile,
      "schema": "lunaflux.qwen3-tokenized-request.v1",
    }
    out.write_string(record.stringify(escape_slash=false) + "\n")
  }
  let data = out.to_string()
  guard @utf8.encode(data).length() <= 16777216 else {
    fail("workload size limit exceeded")
  }
  workload(data)
  publish(output, data)
  println("workload_sha256=" + sha256(@utf8.encode(data)))
}
