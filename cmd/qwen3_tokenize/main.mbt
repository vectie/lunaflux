///|
fn read_texts(request : Json) -> Array[String] raise {
  guard request
    is { "format": "lunaflux.qwen3-text.v1", "texts": Array(rows), .. } &&
    rows.length() <= 128 else {
    fail("expected a Qwen3 text batch of at most 128 rows")
  }
  rows.map(row => {
    guard row is String(text) else { fail("expected text in every input row") }
    text
  })
}

///|
async fn bounded(path : String, limit : Int64) -> Bytes {
  let f = @fs.open(path, mode=ReadOnly)
  defer f.close()
  let n = f.size()
  guard n > 0L && n <= limit else {
    fail("input size outside supported bounds")
  }
  f.read_exactly_at(n.to_int(), position=0L)
}

///|
async fn main {
  guard @env.args() is [_, tokenizer, input, output] && !@fs.exists(output) else {
    fail("usage: qwen3_tokenize TOKENIZER_JSON REQUEST_JSON NEW_RESULT_JSON")
  }
  let texts = read_texts(@json.parse(@utf8.decode(bounded(input, 33554432L))))
  let spec = @json_reader.parse_bytes(
    bounded(tokenizer, 67108864L)[:],
    // A single document per process. No cache, identity claims or payload pass.
    digest=@tokenizer.TokenizerDigest::parse("0".repeat(64)),
    limits={
      max_input_bytes: 128000,
      max_output_tokens: 262144,
      max_decoded_bytes: 1048576,
      max_vocab_entries: 151669,
      max_merge_rules: 1000000,
      max_token_bytes: 4096,
      max_special_tokens: 64,
    },
    max_bytes=67108864,
    max_depth=64,
  )
  guard spec.vocab_size() == 151669 else { fail("expected Qwen3 vocabulary") }
  let mut total = 0
  let ids = []
  for text in texts {
    let encoded = spec.encode_text(
      text,
      special_policy=Allow,
      output_limit=262144,
      truncation=RejectOverflow,
    )
    total += encoded.token_ids.length()
    guard !encoded.truncated && total <= 4194304 else {
      fail("Qwen3 batch too large")
    }
    ids.push(encoded.token_ids)
  }
  let result : Json = { "format": "lunaflux.qwen3-ids.v1", "ids": Json(ids) }
  @fs.write_file(
    output,
    result.stringify(),
    create_mode=CreateNew,
    permission=0o600,
  )
}
