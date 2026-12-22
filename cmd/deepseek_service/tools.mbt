///|
/// The checkpoint uses its own typed DSML protocol. Only named functions
/// declared by this request may become a client-side tool call.
const DSML = "｜DSML｜"

///|
const CALL_START = "<｜DSML｜ calls>"

///|
const CALL_END = "</｜DSML｜ calls>"

///|
priv struct ToolPlan {
  definitions : Map[String, Json]
  parallel : Bool
  prefix : String
  closed : Bool
}

///|
fn safe_name(name : String) -> Bool {
  !name.is_empty() &&
  name
  .iter()
  .all(c => c != '"' && c != '<' && c != '>' && c >= ' ' && c != '｜')
}

///|
fn tool_plan(chat : Chat) -> ToolPlan raise {
  let definitions : Map[String, Json] = Map([])
  for tool in chat.tools.unwrap_or([]) {
    guard tool is { "type": "function", "function": fn_schema, .. } &&
      fn_schema is { "name": String(name), .. } &&
      safe_name(name) &&
      !definitions.contains(name) else {
      fail("invalid function declaration")
    }
    definitions[name] = fn_schema
  }
  // In an ongoing tool exchange keep the original preamble byte-for-byte.
  // The final turn closes the tools after the last result, not at token zero.
  let closed = chat.tool_choice is Some(String("none")) &&
    !definitions.is_empty() &&
    chat.messages.last() is Some({ role: "tool", .. })
  let prefix = match chat.tool_choice {
    None | Some(Null | String("auto")) => ""
    Some(String("none")) => {
      if !closed {
        definitions.clear()
      }
      ""
    }
    Some(String("required")) if !definitions.is_empty() =>
      "\n\n" + CALL_START + "\n"
    Some({ "type": "function", "function": { "name": String(name), .. }, .. }) if definitions.get(
        name,
      )
      is Some(schema) => {
      definitions.clear()
      definitions[name] = schema
      "\n\n" + CALL_START + "\n<｜DSML｜ invoke name=\"" + name + "\">\n"
    }
    _ => fail("invalid tool_choice")
  }
  {
    definitions,
    prefix,
    closed,
    parallel: chat.parallel_tool_calls.unwrap_or(true),
  }
}

///|
fn tool_instructions(plan : ToolPlan) -> String {
  let schemas = plan.definitions.values().map(v => v.stringify()).to_array()
  let mode = if plan.parallel {
    ""
  } else {
    " Invoke only one function per turn."
  }
  "\n\n## Tools\n\nYou can call the following functions. When a tool is needed, use this format:\n\n" +
  CALL_START +
  "\n<｜DSML｜ invoke name=\"$TOOL_NAME\">\n<｜DSML｜ parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n" +
  CALL_END +
  "\n\nUse string=\"true\" for unquoted strings, and string=\"false\" for JSON numbers, booleans, arrays, objects or null. Write one parameter tag per argument. Use one invoke tag per call inside the calls block." +
  mode +
  " After receiving tool results, answer directly when you have enough information.\n\n### Available Tool Schemas\n\n" +
  schemas.join("\n") +
  "\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n"
}

///|
priv struct Invocation {
  id : String
  name : String
  args : Map[String, Json]
}

///|
fn history_call(value : Json) -> Invocation raise {
  guard value
    is {
      "type": "function",
      "id": String(id),
      "function": { "name": String(name), "arguments": args, .. },
      ..
    } &&
    id != "" &&
    safe_name(name) else {
    fail("invalid tool call")
  }
  let parsed = match args {
    String(s) => @json.parse(s)
    _ => args
  }
  guard parsed is Object(fields) else { fail("expected arguments object") }
  { id, name, args: fields, }
}

///|
fn Invocation::markup(call : Invocation) -> String raise {
  let lines = []
  for name, value in call.args {
    guard safe_name(name) else { fail("invalid parameter name") }
    let (flag, content) = match value {
      String(raw) => ("true", raw)
      _ => ("false", value.stringify())
    }
    guard !content.contains(DSML) else { fail("reserved delimiter") }
    lines.push(
      "<｜DSML｜ parameter name=\"" +
      name +
      "\" string=\"" +
      flag +
      "\">" +
      content +
      "</｜DSML｜ parameter>",
    )
  }
  "<｜DSML｜ invoke name=\"" +
  call.name +
  "\">\n" +
  lines.join("\n") +
  "\n</｜DSML｜ invoke>"
}

///|
fn Invocation::openai(call : Invocation, index : Int32?) -> Json {
  let obj : Map[String, Json] = {
    "type": "function",
    "id": Json(call.id),
    "function": {
      "name": call.name,
      "arguments": Json::object(call.args).stringify(),
    },
  }
  if index is Some(i) {
    obj["index"] = Json(i)
  }
  Json::object(obj)
}

///|
/// Parse only a complete terminal block. Never emit executable deltas
/// from an unfinished argument, an unlisted name or a malformed JSON value.
fn parse_invocations(
  plan : ToolPlan,
  block : String,
  req : String,
) -> Array[Invocation] raise {
  guard block.trim().strip_prefix(CALL_START) is Some(rest) &&
    rest.trim().strip_suffix(CALL_END) is Some(body) else {
    fail("incomplete calls")
  }
  let calls = []
  let mut tail = body.trim()
  while !tail.is_empty() {
    guard tail.strip_prefix("<｜DSML｜ invoke name=\"") is Some(head) &&
      head.split_once("\">") is Some((key, after)) &&
      plan.definitions.contains(key.to_owned()) &&
      (plan.parallel || calls.is_empty()) else {
      fail("invalid invocation")
    }
    let name = key.to_owned()
    tail = after.trim_start()
    let args : Map[String, Json] = Map([])
    while tail.strip_prefix("<｜DSML｜ parameter name=\"") is Some(param) {
      guard param.split_once("\" string=\"") is Some((k, attr)) &&
        attr.split_once("\">") is Some((flag, text)) &&
        text.split_once("</｜DSML｜ parameter>") is Some((raw, next)) &&
        safe_name(k.to_owned()) &&
        !args.contains(k.to_owned()) &&
        !raw.contains(DSML) else {
        fail("invalid parameter")
      }
      let value = match flag {
        "true" => Json(raw.to_owned())
        "false" => @json.parse(raw.to_owned())
        _ => fail("invalid parameter type")
      }
      args[k.to_owned()] = value
      tail = next.trim_start()
    }
    guard tail.strip_prefix("</｜DSML｜ invoke>") is Some(next) else {
      fail("incomplete invoke")
    }
    calls.push({ id: "call_\{req}_\{calls.length()}", name, args, })
    tail = next.trim_start()
  }
  guard !calls.is_empty() else { fail("empty block") }
  calls
}

///|
fn tool_reply(
  plan : ToolPlan,
  text : String,
  req : String,
) -> (String, Array[Invocation]) raise {
  guard !plan.definitions.is_empty() else { return (text, []) }
  if plan.closed {
    guard !text.contains(DSML) else { fail("tools are disabled") }
    return (text, [])
  }
  let raw = plan.prefix + text
  guard raw.split_once(CALL_START) is Some((intro, body)) else {
    guard !raw.contains(DSML) else { fail("malformed tool output") }
    return (text, [])
  }
  (intro.to_owned(), parse_invocations(plan, CALL_START + body.to_owned(), req))
}

///|
fn possible_call_start(text : String, sent : Int32) -> Bool {
  if sent == 0 && (text == "\n" || text == "\n\n") {
    return true
  }
  if text.contains("<") {
    for i in 1..<CALL_START.length() {
      if text.has_suffix(CALL_START[:i]) {
        return true
      }
    }
  }
  false
}
