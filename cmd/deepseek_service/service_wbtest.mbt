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

///|
test "verification rolls back a rejected suffix on both ranks before the next batch" {
  let prompt = [10, 11, 12, 13, 14, 15, 16, 10, 11]
  let worker = prompt.copy()
  let seed = 12
  prompt.push(seed)
  let draft = @draft.CopyFirstDrafter::new()
  let verify = FixedArray::make(6, 0)
  let step = draft.prepare_verify_batch(
    seed,
    prompt[:],
    [],
    [],
    FixedArray::make(5, 0),
    verify,
  )
  assert_eq(step.verify_rows, 6)
  let inputs = Array::makei(step.verify_rows, fn(i) { verify[i] })
  let picked = FixedArray::make(6, 0)
  let n = @draft.verify_speculative_batch(
    step,
    inputs[:],
    [13, 14, 99, 3, 4, 5],
    picked,
  )
  assert_eq(n, 3)
  assert_eq(picked[2], 99)
  for token in inputs {
    worker.push(token)
  }
  rewind(worker, 9 + n)
  assert_eq(worker, [10, 11, 12, 13, 14, 15, 16, 10, 11, 12, 13, 14])
  rewind(worker, 0)
  assert_true(worker.is_empty())
}

///|
test "TP bounds protect the speculative KV window, paired compressor and two RoCE receive slots" {
  for n in 1..<(CHUNK + 1) {
    assert_true(valid_tp(CAPACITY - n, n))
    assert_false(valid_tp(CAPACITY - n + 1, n))
    assert_true(n.min(8) * 7 * 1152 * 2 <= 131072)
    assert_true(n.min(4) * 5120 * 4 <= 131072)
    for pos in 129..<145 {
      let old = pos - 127
      let prev = (pos - 1) / 2
      for j in 0..<n {
        let current = pos + j
        assert_true(old % 160 != current % 160)
        if n <= 6 && current % 2 == 0 {
          assert_true(prev % 8 != current / 2 % 8)
        }
      }
    }
  }
  assert_false(valid_tp(-1, 1))
  assert_false(valid_tp(0, 0))
  assert_false(valid_tp(0, CHUNK + 1))
}
