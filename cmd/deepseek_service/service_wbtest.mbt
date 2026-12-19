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
