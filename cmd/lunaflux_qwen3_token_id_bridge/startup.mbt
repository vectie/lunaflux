///|
fn bridge_is_sha256(value : StringView) -> Bool {
  value.length() == 64 &&
  value.all(character => {
    character.is_ascii_digit() || (character >= 'a' && character <= 'f')
  })
}

///|
fn bridge_parse_positive(
  value : String,
  label : String,
) -> Int32 raise BridgeRuntimeError {
  let parsed = @string.parse_int(value, radix=10) catch {
    _ => raise InvalidArgument(label + " is not numeric")
  }
  if parsed <= 0 {
    raise InvalidArgument(label + " is not positive")
  }
  parsed
}

///|
fn bridge_identity_path(
  argument : String,
  label : String,
) -> String raise BridgeRuntimeError {
  let marker = "#sha256="
  guard argument.find(marker) is Some(index) && index > 0 else {
    raise InvalidArgument(label + " is not digest suffixed")
  }
  argument[:index].to_owned()
}

///|
fn bridge_identity_digest(
  argument : String,
  label : String,
) -> String raise BridgeRuntimeError {
  let path = bridge_identity_path(argument, label)
  argument[path.length() + "#sha256=".length():].to_owned()
}

///|
/// Read the tokenizer bytes needed for parsing. The legacy suffix is a label,
/// not a checksum to verify at runtime.
async fn bridge_read_file(
  argument : String,
  maximum_bytes : Int32,
  label : String,
) -> Bytes raise BridgeRuntimeError {
  let marker = "#sha256="
  let path = bridge_identity_path(argument, label)
  let index = path.length()
  let expected = argument[index + marker.length():].to_owned()
  if !path.has_prefix("/") || !bridge_is_sha256(expected) {
    raise InvalidArgument(label + " identity is malformed")
  }
  let bytes = @fs.read_file(path).binary() catch {
    _ => raise StartupIdentity(label + " is unreadable")
  }
  if bytes.length() <= 0 || bytes.length() > maximum_bytes {
    raise StartupIdentity(label + " size exceeds the parsing bound")
  }
  bytes
}

///|
async fn bridge_config(
  args : Array[String],
) -> BridgeConfig raise BridgeRuntimeError {
  if args.length() != 13 {
    raise InvalidArgument(
      "usage: lunaflux_qwen3_token_id_bridge BRIDGE_EXECUTABLE#sha256=HEX TOKENIZER_JSON#sha256=HEX LAUNCH#sha256=HEX C32_CAPACITY_RECEIPT#sha256=HEX LISTEN_ADDR RUNTIME_ADDR MODEL_CONTENT_SHA256 MODEL_PLAN_SHA256 MAX_INPUT_TOKENS MAX_OUTPUT_TOKENS MAX_TOKEN_ID MAX_CONTEXT_TOKENS",
    )
  }
  // The executable, launch and receipt arguments remain positional for CLI
  // compatibility. Serving does not consume their bytes, so do not read them.
  let tokenizer_bytes = bridge_read_file(args[2], 33554432, "Qwen tokenizer")
  if !bridge_is_sha256(args[7]) || !bridge_is_sha256(args[8]) {
    raise InvalidArgument("model identity is malformed")
  }
  let max_input_tokens = bridge_parse_positive(args[9], "input token limit")
  let max_output_tokens = bridge_parse_positive(args[10], "output token limit")
  let max_token_id = bridge_parse_positive(args[11], "maximum token ID")
  let max_context_tokens = bridge_parse_positive(args[12], "context limit")
  if max_input_tokens + max_output_tokens > max_context_tokens {
    raise InvalidArgument("bridge token limits exceed the context limit")
  }
  if !args[5].has_prefix("127.0.0.1:") || !args[6].has_prefix("127.0.0.1:") {
    raise InvalidArgument("bridge and native service must use exact loopback")
  }
  if max_token_id >= 1048576 {
    raise InvalidArgument("maximum token ID exceeds the Qwen bridge bound")
  }
  let tokenizer_digest = @tokenizer.TokenizerDigest::parse(
    bridge_identity_digest(args[2], "Qwen tokenizer"),
  ) catch {
    _ => raise StartupIdentity("Qwen tokenizer digest is invalid")
  }
  let tokenizer_limits : @tokenizer.TokenizerLimits = {
    max_input_bytes: 33554432,
    max_output_tokens,
    max_decoded_bytes: 33554432,
    max_vocab_entries: max_token_id + 1,
    max_merge_rules: max_token_id + 1,
    max_token_bytes: 4096,
    max_special_tokens: 512,
  }
  let tokenizer = @json_reader.parse_bytes(
    tokenizer_bytes,
    digest=tokenizer_digest,
    limits=tokenizer_limits,
    max_bytes=33554432,
    max_depth=128,
  ) catch {
    _ => raise StartupIdentity("Qwen tokenizer schema is unsupported")
  }
  {
    listen_addr: @socket.Addr::parse(args[5]) catch {
      _ => raise InvalidArgument("listen address is malformed")
    },
    runtime_addr: @socket.Addr::parse(args[6]) catch {
      _ => raise InvalidArgument("native runtime address is malformed")
    },
    tokenizer,
    model_content_sha256: args[7],
    model_plan_sha256: args[8],
    max_input_tokens,
    max_output_tokens,
    max_token_id,
    max_context_tokens,
  }
}
