///|
fn call_plan(choice : Json) -> ToolPlan raise {
  tool_plan(
    parse_chat({
      "model": MODEL,
      "messages": [{ "role": "user", "content": "hello" }],
      "tools": [
        { "type": "function", "function": { "name": "lookup" } },
        { "type": "function", "function": { "name": "store" } },
      ],
      "tool_choice": choice,
    }),
  )
}

///|
test "DSML arguments and indexed deltas round trip without type loss" {
  let plan = call_plan("auto")
  let call : Invocation = {
    name: "lookup",
    id: "call_req_0",
    args: {
      "city": "北 京\n& 🏠",
      "n": 7,
      "fast": true,
      "items": [2, { "x": Json::null() }],
    },
  }
  let body = "checking\n" + CALL_START + "\n" + call.markup() + "\n" + CALL_END
  let (intro, calls) = tool_reply(plan, body, "req")
  assert_eq(intro, "checking\n")
  assert_eq(calls.length(), 1)
  assert_eq(calls[0].args, call.args)
  assert_true(
    calls[0].openai(Some(0))
    is {
      "index": Number(0, ..),
      "type": "function",
      "id": "call_req_0",
      "function": { "name": "lookup", "arguments": String(_), .. },
      ..
    },
  )
  let replay = history_call(calls[0].openai(None))
  assert_eq(replay.args, call.args)
  assert_eq(replay.id, call.id)
}

///|
test "required and named choices constrain the native assistant prefix" {
  let named = call_plan({ "type": "function", "function": { "name": "store" } })
  assert_eq(named.definitions.length(), 1)
  let (_, calls) = tool_reply(named, "</｜DSML｜ invoke>\n" + CALL_END, "id")
  assert_eq(calls[0].name, "store")
  assert_true(call_plan("none").definitions.is_empty())
  assert_true(call_plan("required").prefix.contains(CALL_START))
  assert_true(
    (Some(call_plan({ "type": "function", "function": { "name": "missing" } })) catch {
      _ => None
    })
    is None,
  )
}

///|
test "incomplete, invalid, unlisted and disallowed parallel calls never execute" {
  let plan = call_plan("auto")
  let invoke = "<｜DSML｜ invoke name=\"lookup\">\n</｜DSML｜ invoke>"
  let pair = CALL_START + invoke + invoke + CALL_END
  let (_, calls) = tool_reply(plan, pair, "id")
  assert_eq(calls.length(), 2)
  assert_true(calls[0].id != calls[1].id)
  assert_true(
    (Some(tool_reply({ ..plan, parallel: false, }, pair, "r")) catch {
      _ => None
    })
    is None,
  )
  for
    bad in [
      CALL_START + invoke,
      CALL_START + CALL_END,
      pair + "junk",
      CALL_START +
      "<｜DSML｜ invoke name=\"foo\"></｜DSML｜ invoke>" +
      CALL_END,
      CALL_START +
      "<｜DSML｜ invoke name=\"lookup\"><｜DSML｜ parameter name=\"arg\" string=\"false\">bad</｜DSML｜ parameter></｜DSML｜ invoke>" +
      CALL_END,
    ] {
    assert_true((Some(tool_reply(plan, bad, "id")) catch { _ => None }) is None)
  }
  assert_true(tool_reply(plan, "2 < 3", "r").1.is_empty())
}

///|
test "an assistant call can omit content or provide explicit null before a result" {
  let chat = parse_chat({
    "model": MODEL,
    "messages": [
      { "role": "assistant", "tool_calls": [{ "id": "x" }] },
      {
        "role": "assistant",
        "content": Json::null(),
        "tool_calls": [{ "id": "y" }],
      },
      { "role": "tool", "content": "42", "tool_call_id": "y" },
    ],
  })
  assert_true(chat.messages[0].content is Null)
  assert_true(chat.messages[1].content is Null)
  assert_eq(chat.messages[2].tool_call_id, Some("y"))
}

///|
test "SDK null fields do not invalidate prior assistant text turns" {
  let chat = parse_chat({
    "model": MODEL,
    "tools": Json::null(),
    "max_tokens": Json::null(),
    "parallel_tool_calls": Json::null(),
    "stream": Json::null(),
    "messages": [
      { "role": "user", "content": "hello", "tool_call_id": Json::null() },
      { "role": "assistant", "content": "hi", "tool_calls": Json::null() },
    ],
  })
  assert_true(chat.messages[1].tool_calls is None)
  assert_true(chat.messages[0].tool_call_id is None)
  assert_true(tool_plan(chat).definitions.is_empty())
}

///|
test "only a partial marker holds back streamed tool-enabled text" {
  for i in 1..<CALL_START.length() {
    assert_true(possible_call_start("\n\n" + CALL_START[:i].to_owned(), 0))
  }
  assert_false(possible_call_start("<html>", 0))
  assert_false(possible_call_start("2 < 3", 8))
  assert_true(possible_call_start("\n\n", 0))
  assert_false(possible_call_start("\n\n", 1))
}

///|
test "the encoder orders parallel tool results by invocation ID and rejects broken chains" {
  let vocab : Array[@tokenizer.VocabularyEntry] = []
  for i in 0..<256 {
    let piece : Bytes = [i.to_byte()]
    vocab.push({ token_id: i, piece, kind: Normal, })
  }
  let spec = @tokenizer.TokenizerSpec::new(
    vocab,
    [],
    @tokenizer.TokenizerDigest::parse("0123456789abcdef".repeat(4)),
    {
      max_input_bytes: INPUT_LIMIT,
      max_output_tokens: INPUT_LIMIT,
      max_decoded_bytes: INPUT_LIMIT,
      max_vocab_entries: 256,
      max_merge_rules: 1,
      max_token_bytes: 64,
      max_special_tokens: 1,
    },
  )
  let user : Message = @json.from_json({ "role": "user", "content": "check" })
  let ask : Message = @json.from_json({
    "role": "assistant",
    "content": Json::null(),
    "tool_calls": [
      {
        "id": "a",
        "type": "function",
        "function": { "name": "lookup", "arguments": "{}" },
      },
      {
        "id": "b",
        "type": "function",
        "function": { "name": "lookup", "arguments": "{}" },
      },
    ],
  })
  let a : Message = @json.from_json({
    "role": "tool",
    "tool_call_id": "a",
    "content": "first",
  })
  let b : Message = @json.from_json({
    "role": "tool",
    "tool_call_id": "b",
    "content": "second",
  })
  let plan = call_plan("auto")
  let user_start = Ref(0)
  let forward = encode(spec, [user, ask, a, b], plan~, user_start~)
  let before = Ref(0)
  ignore(encode(spec, [user], plan~, user_start=before))
  assert_true(before.val > 0)
  assert_eq(user_start.val, before.val)
  assert_eq(forward[user_start.val], 128803)
  let closed_plan = tool_plan({
    ..parse_chat({
      "model": MODEL,
      "messages": [],
      "tools": [
        { "type": "function", "function": { "name": "lookup" } },
        { "type": "function", "function": { "name": "store" } },
      ],
      "tool_choice": "none",
    }),
    messages: [user, ask, a, b],
  })
  assert_true(closed_plan.closed)
  let closed = encode(spec, [user, ask, a, b], plan=closed_plan)
  assert_true(closed.length() > forward.length())
  assert_eq(closed[:forward.length() - 2], forward[:forward.length() - 2])
  let (_, calls) = tool_reply(closed_plan, "done", "id")
  assert_true(calls.is_empty())
  assert_true(
    (Some(tool_reply(closed_plan, CALL_START + CALL_END, "id")) catch {
      _ => None
    })
    is None,
  )
  let context : Message = @json.from_json({
    "role": "user",
    "content": [{ "type": "text", "text": "context" }],
  })
  let combined : Message = @json.from_json({
    "role": "user",
    "content": "check\n\ncontext\n\ncheck",
  })
  assert_eq(
    encode(spec, [user, context, user], plan~),
    encode(spec, [combined], plan~),
  )
  assert_eq(
    encode(spec, [user, context, user, ask, a, b], plan~),
    encode(spec, [combined, ask, a, b], plan~),
  )
  let invalid = { ..user, tool_call_id: Some("unexpected"), }
  let resumed = encode(spec, [user, ask, a, b, user, context, user], plan~)
  assert_eq(resumed, encode(spec, [user, ask, b, a, combined], plan~))
  assert_eq(resumed[:forward.length() - 2], forward[:forward.length() - 2])
  assert_true(resumed.length() > forward.length())
  assert_eq(forward, encode(spec, [user, ask, b, a], plan~))
  assert_true(forward.contains(128825))
  assert_eq(forward[1], 128799)
  for
    broken in [
      [user, ask],
      [user, ask, a],
      [user, ask, a, a],
      [user, a],
      [user, ask, a, user],
      [user, invalid],
      [user, ask, a, b, invalid],
      [user, ask, a, b, a, user],
    ] {
    assert_true((Some(encode(spec, broken, plan~)) catch { _ => None }) is None)
  }
}

///|
test "admission scales reads for long histories without allocating the entire body limit" {
  assert_eq(request_read_size(Some("123")), 123)
  let window = request_read_size(None)
  assert_true(window > 8192 && window < BODY_LIMIT)
  assert_eq(request_read_size(Some("99999999")), window)
  assert_eq(request_read_size(Some("0")), window)
}

///|
test "upload fragments coalesce into one event loop tick without delaying idle decode" {
  let ingress : Ingress = { pending: false, }
  assert_eq(ingress.take_tick_ms(), 0)
  for _ in 0..<79 {
    ingress.pending = true
  }
  assert_eq(ingress.take_tick_ms(), 1)
  assert_eq(ingress.take_tick_ms(), 0)
  ingress.pending = true
  assert_eq(ingress.take_tick_ms(), 1)
}
