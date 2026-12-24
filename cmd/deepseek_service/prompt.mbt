///|
fn parse_chat(raw : Json) -> Chat raise {
  guard raw is Object(fields) && fields.get("messages") is Some(Array(turns)) else {
    fail("missing messages")
  }
  // Some SDKs serialize unused options as null, including on every
  // historical assistant turn. Derived optional fields require omission.
  for
    key in [
      "tools", "parallel_tool_calls", "max_tokens", "max_completion_tokens", "stream",
      "cache_prompt", "prompt_cache_key",
    ] {
    if fields.get(key) is Some(Null) {
      fields.remove(key)
    }
  }
  for turn in turns {
    guard turn is Object(message) else { fail("invalid message") }
    for key in ["tool_calls", "tool_call_id"] {
      if message.get(key) is Some(Null) {
        message.remove(key)
      }
    }
    if message.get("role") is Some(String("assistant")) &&
      !message.contains("content") {
      message["content"] = Json::null()
    }
  }
  @json.from_json(raw)
}

///|
priv suberror PromptError {
  InvalidTurn
  InputTooLong
}

///|
fn encode(
  spec : @tokenizer.TokenizerSpec,
  messages : Array[Message],
  images~ : Array[VisionInput] = [],
  user_start~ : Ref[Int32] = Ref(0),
  template_end~ : Ref[Int32] = Ref(0),
  plan~ : ToolPlan = {
    definitions: {},
    parallel: true,
    prefix: "",
    closed: false,
  },
) -> Array[Int32] raise {
  let ids = [0]
  fn add_text(text : String) -> Unit raise {
    if text.is_empty() {
      return
    }
    let result = spec.encode_text(
      text,
      special_policy=AsOrdinary,
      output_limit=INPUT_LIMIT,
      truncation=RejectOverflow,
    )
    guard ids.length() + result.token_ids.length() <= INPUT_LIMIT else {
      raise InputTooLong
    }
    for t in result.token_ids {
      ids.push(t)
    }
  }
  fn add_markup(text : String) -> Unit raise {
    let mut rest = text[:]
    while rest.split_once(DSML) is Some((before, after)) {
      add_text(before.to_owned())
      ids.push(128825)
      rest = after
    }
    add_text(rest.to_owned())
  }
  let mut answer = false
  let enabled = !plan.definitions.is_empty()
  let pending : Array[Invocation] = []
  let results : Map[String, String] = Map([])
  if enabled {
    ids.push(128799)
    if !messages.is_empty() && messages[0].role == "system" {
      for part in content_parts(messages[0]) {
        guard part is Words(s) else { fail("expected system text") }
        add_text(s)
      }
    }
    add_markup(tool_instructions(plan))
  }
  for i, msg in messages {
    let calls = msg.tool_calls.unwrap_or([])
    guard (calls.is_empty() || msg.role == "assistant") &&
      (msg.tool_call_id is None || msg.role == "tool") else {
      fail("misplaced tool fields")
    }
    if !pending.is_empty() {
      guard msg.role == "tool" &&
        msg.tool_call_id is Some(id) &&
        pending.any(c => c.id == id) &&
        !results.contains(id) else {
        fail("unexpected tool result")
      }
      let parts = []
      for part in content_parts(msg) {
        guard part is Words(s) else { fail("expected tool text") }
        parts.push(s)
      }
      results[id] = parts.join("\n")
      if results.length() == pending.length() {
        ids.push(128803)
        for j, call in pending {
          if j > 0 {
            add_text("\n\n")
          }
          add_text("<tool_result>" + results[call.id] + "</tool_result>")
        }
        results.clear()
        pending.clear()
        answer = true
      }
      continue
    }
    if msg.role == "user" && template_end.val == 0 {
      template_end.val = ids.length()
    }
    match msg.role {
      "system" if i == 0 => if enabled { continue }
      // A client may send workspace context, instructions and the question
      // as separate user messages. Keep all parts in one model turn.
      "user" if i > 0 && messages[i - 1].role == "user" => add_text("\n\n")
      // A client can interrupt after all tool results, before the next
      // assistant reply. The pending-call guard above rejects partial
      // groups. Append the new instruction outside the closed result tags.
      "user" if i > 0 && messages[i - 1].role == "tool" => {
        user_start.val = ids.length()
        add_text("\n\n")
      }
      "user" if !answer => {
        // A tool-result group uses the same delimiter. Only a real user
        // turn moves the shared checkpoint, including on later tool calls.
        user_start.val = ids.length()
        ids.push(128803)
        answer = true
      }
      "assistant" if answer => {
        ids.push(128804)
        ids.push(128822)
        answer = false
      }
      _ => raise InvalidTurn
    }
    if calls.is_empty() || !(msg.content is Null) {
      for part in content_parts(msg) {
        match part {
          Words(text) => add_text(text)
          Inline(data) => {
            let image = prepare_image(data, ids.length(), images)
            guard ids.length() + image.grid.slots() <= INPUT_LIMIT else {
              raise InputTooLong
            }
            images.push(image)
            for _ in 0..<image.grid.slots() {
              ids.push(VISUAL_ROW)
            }
          }
        }
      }
    }
    if msg.role == "assistant" {
      if !calls.is_empty() {
        add_markup("\n\n" + CALL_START + "\n")
        for value in calls {
          let call = history_call(value)
          guard !pending.any(c => c.id == call.id) else {
            fail("duplicate tool call ID")
          }
          pending.push(call)
          add_markup(call.markup() + "\n")
        }
        add_markup(CALL_END)
      }
      ids.push(1)
    }
  }
  guard answer && pending.is_empty() else { raise InvalidTurn }
  if plan.closed {
    add_text(
      "\n\nTools are now disabled. Answer the user from the available results. Return the final answer only, without any tool calls or protocol markup.",
    )
  }
  ids.push(128804)
  ids.push(128822)
  add_markup(plan.prefix)
  guard ids.length() <= INPUT_LIMIT else { raise InputTooLong }
  ids
}
