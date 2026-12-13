///|
/// A historical campaign declaration is data only. No path or endpoint in it
/// is ever executed, connected to or used to open a local file.
priv struct Matrix {
  engines : Array[String]
  profiles : Array[Profile]
}

///|
priv struct Profile {
  name : String
  concurrency : Int32
  requests : Int32
  output : Int32
  input : Int32
}

///|
fn object(value : Json, count : Int32) -> Map[String, Json] raise {
  guard value is Object(fields) && fields.length() == count else {
    fail("unexpected object shape")
  }
  fields
}

///|
fn field(map : Map[String, Json], name : String) -> Json raise {
  guard map.get(name) is Some(value) else { fail("missing " + name) }
  value
}

///|
fn text(map : Map[String, Json], name : String) -> String raise {
  guard field(map, name) is String(s) && !s.is_empty() else {
    fail("expected text in " + name)
  }
  s
}

///|
fn number(
  map : Map[String, Json],
  key : String,
  low : Int32,
  high : Int32,
) -> Int32 raise {
  let value = field(map, key)
  let n : Int32 = @json.from_json(value)
  guard n >= low && n <= high && value.stringify() == n.to_string() else {
    fail("invalid integer in " + key)
  }
  n
}

///|
fn pin(arg : String) -> (String, String) raise {
  guard arg.split("#sha256=").to_array() is [path, digest] &&
    path.has_prefix("/") &&
    valid_sha(digest.to_owned()) else {
    fail("invalid archive identity")
  }
  (path.to_owned(), digest.to_owned())
}

///|
fn endpoint(address : String) -> Int32 raise {
  guard address.split(":").to_array() is ["127.0.0.1", digits] &&
    digits.iter().all(c => c >= '0' && c <= '9') else {
    fail("invalid loopback address")
  }
  let port = @string.parse_int(digits)
  guard port > 0 && port <= 65535 else { fail("invalid endpoint port") }
  port
}

///|
fn native_lifecycle(
  engine : Map[String, Json],
  root : String,
  port : Int32,
  max_output : Int32,
) -> Unit raise {
  let native = object(field(engine, "lunaflux_lifecycle"), 13)
  ignore(pin(text(engine, "authenticated_capacity_receipt")))
  for key in ["bridge_executable", "supervisor_executable", "release_bind"] {
    ignore(pin(text(native, key)))
  }
  let (deployment, digest) = pin(text(native, "deployment"))
  guard text(engine, "environment_prefix") == "native" &&
    valid_sha(text(engine, "revision_sha256")) &&
    text(engine, "revision_sha256") == text(engine, "package_version") &&
    valid_sha(text(native, "model_plan_sha256")) &&
    pin(text(native, "runtime_executable")).1 ==
    text(engine, "executable_sha256") &&
    pin(text(native, "tokenizer_json")) ==
    (root + "/tokenizer.json", text(engine, "tokenizer_json_sha256")) &&
    pin(text(native, "launch_file")) ==
    (deployment + "/lunaflux.launch.json", digest) &&
    digest == text(engine, "configuration_sha256") &&
    endpoint(text(native, "runtime_address")) != port else {
    fail("LunaFlux lifecycle identity mismatch")
  }
  let input = number(native, "max_input_tokens", 1, 2147483647)
  let output = number(native, "max_output_tokens", max_output, 2147483647)
  ignore(number(native, "max_token_id", 1, 2147483647))
  guard number(native, "max_context_tokens", 1, 2147483647) - input >= output else {
    fail("context limits inconsistent")
  }
}

///|
fn engine_identity(
  declaration : Json,
  name : String,
  model : Map[String, Json],
  tokenizer : Map[String, Json],
  max_output : Int32,
) -> Unit raise {
  let engine = object(declaration, 20)
  let (adapter, path) = match name {
    "lunaflux" => ("lunaflux-token-ids-sse-v1", "/benchmark/v1/token-ids")
    "vllm" => ("vllm-completions-sse-v1", "/v1/completions")
    "sglang" => ("sglang-generate-sse-v1", "/generate")
    "llama.cpp" => ("llama-cpp-completion-sse-v1", "/completion")
    _ => fail("unknown engine")
  }
  let url = text(engine, "endpoint")
  guard text(engine, "name") == name &&
    text(engine, "adapter") == adapter &&
    url.has_prefix("http://") &&
    url.has_suffix(path) &&
    url.length() > 7 + path.length() &&
    text(engine, "model_alias") == "Qwen3-0.6B" &&
    valid_sha(text(engine, "configuration_sha256")) &&
    valid_sha(text(engine, "executable_sha256")) else {
    fail("invalid engine or endpoint")
  }
  let addr = url[7:url.length() - path.length()].to_owned()
  let port = endpoint(addr)
  guard text(engine, "health_endpoint") == "http://" + addr + "/health" else {
    fail("health endpoint drift")
  }
  for
    key in [
      "source_model_inventory_sha256", "config_sha256", "model_content_sha256",
    ] {
    guard text(engine, key) == text(model, key) else { fail("model drift") }
  }
  for
    key in [
      "tokenizer_json_sha256", "tokenizer_config_sha256", "chat_template_sha256",
    ] {
    guard text(engine, key) == text(tokenizer, key) else {
      fail("tokenizer drift")
    }
  }
  if name == "lunaflux" {
    native_lifecycle(engine, text(model, "source_model_root"), port, max_output)
  } else {
    ignore(text(engine, "package_version"))
    guard text(engine, "environment_prefix").has_prefix("/") &&
      field(engine, "revision_sha256") is Null &&
      field(engine, "authenticated_capacity_receipt") is Null &&
      field(engine, "lunaflux_lifecycle") is Null else {
      fail("invalid baseline claims")
    }
  }
  let lifecycle = object(field(engine, "lifecycle"), 7)
  let expected : Json = if name == "sglang" { [-15, -9, 0] } else { [-15, 0] }
  guard text(lifecycle, "launcher").has_prefix("/") &&
    valid_sha(text(lifecycle, "launcher_sha256")) &&
    text(lifecycle, "runtime_executable_sha256") ==
    text(engine, "executable_sha256") &&
    field(lifecycle, "expected_exit_codes") == expected else {
    fail("invalid lifecycle settings")
  }
  ignore(number(lifecycle, "startup_timeout_seconds", 1, 3600))
  ignore(number(lifecycle, "shutdown_timeout_seconds", 1, 300))
  ignore(number(lifecycle, "drain_quiet_millis", 0, 60000))
  let policy : Json = {
    "prefix_reuse": false,
    "scheduler_policy": "fcfs",
    "kv_cache_dtype": "auto",
    "max_concurrent_sequences": 32,
    "ignore_eos": true,
  }
  guard field(engine, "execution_policy") == policy else {
    fail("execution policy drift")
  }
}

///|
fn campaign(doc : Json) -> Matrix raise {
  let fields = object(doc, 12)
  let vector = match text(fields, "schema") {
    "lunaflux.qwen3-comparison-campaign.v1" => false
    "lunaflux.qwen3-comparison-campaign.v2" => true
    _ => fail("unsupported archive schema")
  }
  let engines = ["lunaflux", "vllm", "sglang"]
  if vector {
    engines.push("llama.cpp")
  }
  let model = object(field(fields, "model"), 9)
  let tokenizer = object(field(fields, "tokenizer"), 4)
  let sampling : Json = {
    "mode": "greedy",
    "temperature": 0,
    "top_p": 1,
    "seed": 0,
    "ignore_eos": true,
  }
  guard text(model, "family") == "qwen3" &&
    text(model, "model_id") == "Qwen3-0.6B" &&
    text(model, "source_model_root").has_prefix("/") &&
    text(model, "source_model_inventory").has_prefix("/") &&
    field(tokenizer, "add_generation_prompt") is True &&
    field(fields, "sampling") == sampling &&
    number(fields, "trials_per_profile", 3, 4) == engines.length() &&
    text(fields, "ollama_inference_rule") ==
    "forbidden: no Ollama result may be inferred" else {
    fail("unexpected model or sampling policy")
  }
  for
    key in [
      "config_sha256", "model_content_sha256", "source_model_inventory_sha256", "lunaflux_numeric_artifact_sha256",
      "lunaflux_weight_route_manifest_sha256",
    ] {
    guard valid_sha(text(model, key)) else {
      fail("invalid source model identity")
    }
  }
  for
    key in [
      "tokenizer_json_sha256", "tokenizer_config_sha256", "chat_template_sha256",
    ] {
    guard valid_sha(text(tokenizer, key)) else {
      fail("invalid tokenizer identity")
    }
  }
  ignore(number(fields, "warmup_rounds_per_profile", 1, 2147483647))
  ignore(number(fields, "request_timeout_seconds", 1, 3600))
  ignore(number(fields, "hardware_concurrency_ceiling", 32, 2147483647))
  let shapes = if vector {
    [
      ("decode", 59, 256),
      ("prefill", 128, 128),
      ("prefill", 512, 64),
      ("prefill", 1528, 32),
    ]
  } else {
    [("prefill", 0, 0), ("decode", 0, 0)]
  }
  guard field(fields, "profiles") is Array(items) &&
    items.length() == shapes.length() * 3 else {
    fail("profile matrix incomplete")
  }
  let profiles = []
  let mut max_output = 0
  for shape in shapes {
    let (kind, input, output) = shape
    for concurrency in [1, 8, 32] {
      let profile = object(items[profiles.length()], if vector { 6 } else { 5 })
      let name = if vector {
        "\{kind}-i\{input}-o\{output}-c\{concurrency}"
      } else {
        "\{kind}-c\{concurrency}"
      }
      let length = number(profile, "output_tokens", 1, 2147483647)
      guard text(profile, "class") == kind &&
        text(profile, "name") == name &&
        number(profile, "concurrency", 1, 32) == concurrency &&
        (
          !vector ||
          (
            number(profile, "input_tokens", 1, 1528) == input &&
            length == output
          )
        ) else {
        fail("profile shape or order drift")
      }
      let requests = number(profile, "request_count", concurrency, 65536)
      profiles.push(Profile::{
        name,
        concurrency,
        requests,
        input,
        output: length,
      })
      max_output = Int32::max(max_output, length)
    }
  }
  guard field(fields, "engines") is Array(descriptors) &&
    descriptors.length() == engines.length() else {
    fail("incomplete engine declarations")
  }
  for i, name in engines {
    engine_identity(descriptors[i], name, model, tokenizer, max_output)
  }
  let gpu = object(field(fields, "gpu"), 7)
  guard text(gpu, "nvidia_smi").has_prefix("/") &&
    text(gpu, "uuid").has_prefix("GPU-") else {
    fail("missing archived hardware identity")
  }
  ignore(number(gpu, "sample_interval_millis", 10, 1000))
  ignore(number(gpu, "clean_memory_used_max_mib", 0, 8192))
  ignore(number(gpu, "clean_timeout_seconds", 1, 3600))
  ignore(number(gpu, "clean_poll_interval_millis", 50, 10000))
  ignore(number(gpu, "cooldown_seconds", 0, 600))
  { engines, profiles, }
}
