///|
const MODEL = "deepseek-v4.1-flash-1214"

///|
const CHUNK = 512

///|
const INPUT_LIMIT = 524288

///|
const DEFAULT_OUTPUT = 32768

///|
const CAPACITY : Int32 = @decode.POSITION_CAPACITY

///|
const OUTPUT_LIMIT : Int32 = CAPACITY - INPUT_LIMIT

///|
const BODY_LIMIT = 8388608

///|
#derive(FromJson)
priv struct Message {
  role : String
  content : Json
  tool_calls : Array[Json]?
  tool_call_id : String?
}

///|
#derive(FromJson)
priv struct Chat {
  model : String
  messages : Array[Message]
  max_tokens : Int32?
  max_completion_tokens : Int32?
  stream : Bool?
  cache_prompt : Bool?
  prompt_cache_key : String?
  tools : Array[Json]?
  tool_choice : Json?
  parallel_tool_calls : Bool?
}

///|
fn Chat::budget(chat : Chat) -> Int32 {
  chat.max_completion_tokens.unwrap_or(
    chat.max_tokens.unwrap_or(DEFAULT_OUTPUT),
  )
}

///|
fn Chat::valid_budget(chat : Chat) -> Bool {
  chat.budget() > 0 && chat.budget() <= OUTPUT_LIMIT
}
