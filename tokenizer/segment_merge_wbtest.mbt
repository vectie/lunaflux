///|
test "independent BPE segments keep rank order across bounded steps and worker reuse" {
  let spec = qwen3_test_spec()
  let worker = LunaTokenizerWorker::new(
    spec,
    input_capacity=1024,
    output_capacity=1024,
    LunaTokenizerStepBudget::new(1),
  )
  for
    (s, ids) in [
      ("hello,2can't", [263, 44, 50, 257, 258]),
      ("can1hello2Café", [257, 49, 263, 50, 271]),
      ("", []),
      ("hello,2hello", [263, 44, 50, 263]),
    ] {
    let work = worker.begin_bytes(
      @utf8.encode(s),
      special_policy=AsOrdinary,
      output_limit=1024,
      truncation=RejectOverflow,
    )
    while work.progress() is LunaTokenizerPending {
      assert_eq(work.last_work_units(), 1)
    }
    assert_eq(work.token_count(), ids.length())
    let out = FixedArray::make(ids.length(), -1)
    for i in 0..<ids.length() {
      work.copy_tokens_to(out, source_offset=i, destination_offset=i, length=1)
      assert_eq(out[i], ids[i])
    }
    work.abort()
  }
}

///|
test "direct lookup and ranked fallback alternate across irreversible separators" {
  let vocab = luna_work_vocabulary()
  for piece in [b"ab", b"abc", b"123", b"abc123"] {
    vocab.push({ token_id: vocab.length(), piece, kind: Normal, })
  }
  let spec = TokenizerSpec::new_digit_triplet_bpe(
    vocab,
    [
      { left_token_id: 97, right_token_id: 98, result_token_id: 256, },
      { left_token_id: 257, right_token_id: 258, result_token_id: 259, },
    ],
    luna_work_digest(),
    luna_work_limits(),
    ignore_merges=true,
  )
  assert_eq(
    spec.encode_text(
      "abc123abx123abc",
      special_policy=AsOrdinary,
      output_limit=8,
      truncation=RejectOverflow,
    ).token_ids,
    [257, 258, 256, 120, 258, 257],
  )
}
