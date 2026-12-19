///|
test "runtime token only accepts the full bearer value" {
  let token = "0123456789abcdefghijklmnopqrstuv"
  assert_true(authorized("Bearer " + token, token))
  assert_false(authorized(token, token))
  assert_false(authorized("Bearer " + token + " ", token))
  assert_false(authorized("Bearer 0123456789abcdefghijklmnopqrstuw", token))
}

///|
test "chat payload may omit all optional generation fields" {
  let value : Chat = @json.from_json({
    "model": MODEL,
    "messages": [{ "role": "user", "content": "你好" }],
  })
  assert_eq(value.messages[0].content, "你好")
  assert_eq(value.max_tokens, None)
  assert_eq(value.stream, None)
}

///|
test "rank wire format preserves high vocabulary ids and final position" {
  let payload = @buffer.Buffer()
  payload.write_int_le(129279)
  payload.write_int_le(511)
  let bytes = payload.to_bytes()
  assert_eq(bytes.length(), 8)
  assert_eq(le(bytes, 0), 129279)
  assert_eq(le(bytes, 4), 511)
}

///|
test "the template-inclusive input and completion have independent budgets" {
  assert_eq(INPUT_LIMIT, 524288)
  assert_eq(OUTPUT_LIMIT, 16384)
  assert_true(valid_chunk(INPUT_LIMIT - CHUNK, CHUNK))
  assert_true(valid_chunk(CAPACITY - CHUNK, CHUNK))
  assert_true(valid_chunk(CAPACITY - 1, 1))
  assert_false(valid_chunk(CAPACITY, 1))
  assert_false(valid_chunk(CAPACITY - 2, CHUNK))
  assert_false(valid_chunk(-1, 1))
  assert_false(valid_chunk(1, CHUNK))
  assert_false(valid_chunk(0, 0))
  assert_false(valid_chunk(0, 2147483647))
}

///|
test "only layers with indexer queries refresh the shortlist" {
  let layers = []
  for l in 0..<40 {
    if index_layer(l) {
      layers.push(l)
    }
  }
  assert_eq(layers, [2, 8, 14, 20, 24, 28, 32, 36])
}

///|
test "a prefetched window preserves the old ring order without losing the oldest live key" {
  for base in [0, 120, 128, 136, 512, 1024, CAPACITY - CHUNK] {
    for row in 0..<CHUNK {
      let pos = base + row
      let end = base + CHUNK - 1
      for j in 0..<(pos + 1).min(128) {
        let absolute = j + 128 * ((pos - j) / 128)
        assert_true(absolute <= pos && pos - absolute < 128)
        assert_true(end - absolute < 128 + CHUNK)
      }
    }
  }
}

///|
test "the preflight and live endpoint share the same independent output cap" {
  let chat : Chat = @json.from_json({
    "messages": [],
    "model": MODEL,
    "max_tokens": 16384,
  })
  assert_true(chat.valid_budget())
  assert_false({ ..chat, max_tokens: Some(16385), }.valid_budget())
  assert_false({ ..chat, max_completion_tokens: Some(0), }.valid_budget())
}
