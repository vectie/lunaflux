///|
fn inbound_bytes(text : String) -> FixedArray[Byte] {
  let encoded = @utf8.encode(text)
  FixedArray::makei(encoded.length(), index => encoded[index])
}

///|
fn inbound_identity() -> @spec.ModelIdentity raise {
  @spec.ModelIdentity::new(
    @spec.ContentDigest::from_sha256(
      "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
    ),
    @spec.PlanDigest::from_sha256(
      "abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789",
    ),
  )
}

///|
fn inbound_template(
  inference : @inference.InferenceLimits,
  maximum~ : Int32 = 64,
  document_prefix~ : FixedArray[Byte] = [],
) -> LunaOpenAIChatTemplate raise {
  LunaOpenAIChatTemplate::new(
    inference,
    inbound_bytes("<S>"),
    inbound_bytes("</S>"),
    inbound_bytes("<U>"),
    inbound_bytes("</U>"),
    inbound_bytes("<A>"),
    inbound_bytes("</A>"),
    inbound_bytes("<A>"),
    max_rendered_prompt_bytes=maximum,
    document_prefix~,
  )
}

///|
fn inbound_workspace(
  inference : @inference.InferenceLimits,
  budget : Int32,
  template_maximum~ : Int32 = 64,
  max_messages~ : Int32 = 8,
  max_new_tokens~ : Int32 = 4,
  context_ceiling~ : Int32 = 16,
  document_prefix~ : FixedArray[Byte] = [],
  required_stop_tokens~ : ArrayView[Int32] = [],
  template_response_input~ : Bool = false,
  alternate_model~ : Bytes = b"",
  fixed_reasoning_effort~ : Bytes = b"",
) -> LunaOpenAIInboundWorkspace raise {
  let model = inbound_bytes("model-x")
  LunaOpenAIInboundWorkspace::new(
    inference,
    LunaOpenAICompatStepBudget::new(budget),
    LunaOpenAIInboundLimits::new(
      max_messages~,
      required_stop_tokens~,
      template_response_input~,
      alternate_model~,
      fixed_reasoning_effort~,
    ),
    inbound_template(inference, maximum=template_maximum, document_prefix~),
    model,
    model_alias_offset=0,
    model_alias_length=model.length(),
    inbound_identity(),
    @inference.CacheScope::from_ascii(b"openai", inference),
    max_new_tokens~,
    context_ceiling~,
    @inference.SamplingParameters::greedy(),
    @inference.SamplingSeed::new(7UL),
    @inference.DeadlineBudget::from_milliseconds(5000UL, inference),
  )
}

///|
fn inbound_http_raw_view(
  route : Int32,
  body_bytes : FixedArray[Byte],
  chunk~ : Int32 = 2147483647,
) -> @http1.LunaHttp1View raise {
  let secret = inbound_bytes("secret")
  let policy = @api_auth.LunaApiAuthPolicy::new(
    secret,
    source_offset=0,
    length=secret.length(),
    maximum_credential_bytes=8,
  )
  let workspace = @http1.LunaHttp1Workspace::new(
    @http1.LunaHttp1Limits::new(max_head_bytes=1024, max_body_bytes=2048),
    @http1.LunaHttp1StepBudget::new(17),
    policy,
  )
  let path = if route == 1 { "/v1/responses" } else { "/v1/chat/completions" }
  let head = inbound_bytes(
    "POST " +
    path +
    " HTTP/1.1\r\n" +
    "Authorization: Bearer secret\r\n" +
    "Content-Length: " +
    body_bytes.length().to_string() +
    "\r\n" +
    "Content-Type: application/json\r\n\r\n",
  )
  let request : FixedArray[Byte] = FixedArray::make(
    head.length() + body_bytes.length(),
    0,
  )
  for index in 0..<head.length() {
    request[index] = head[index]
  }
  for index in 0..<body_bytes.length() {
    request[head.length() + index] = body_bytes[index]
  }
  let work = workspace.begin()
  let mut offset = 0
  while offset < request.length() {
    let consumed = work.offer(
      request,
      source_offset=offset,
      length=Int32::min(chunk, request.length() - offset),
    )
    offset += consumed
    if consumed == 0 {
      ignore(work.progress())
    }
  }
  while work.state() != LunaHttp1Ready {
    ignore(work.progress())
  }
  work.take_view()
}

///|
fn inbound_http_view(
  route : Int32,
  body : String,
  chunk~ : Int32 = 2147483647,
) -> @http1.LunaHttp1View raise {
  inbound_http_raw_view(route, inbound_bytes(body), chunk~)
}

///|
fn inbound_encode(
  workspace : LunaOpenAIInboundWorkspace,
  http : @http1.LunaHttp1View,
  request_id~ : UInt64 = 42UL,
) -> (FixedArray[Byte], UInt64) raise {
  let work = workspace.begin(http, @inference.RequestId::new(request_id))
  while work.state() == LunaOpenAIInboundPending {
    assert_eq(work.progress(), LunaOpenAIInboundAdvanced)
    assert_true(work.last_work_units() > 0)
    assert_true(work.last_work_units() <= workspace.budget.work_units())
  }
  if work.state() == LunaOpenAIInboundFailed {
    raise work.failure()
  }
  let total = work.total_work_units()
  let view = work.take_view()
  let handoff = view.handoff()
  let inference = handoff.inference_limits()
  let prompt = Bytes::makei(handoff.prompt_length(), index => {
    handoff.prompt_byte_at(index)
  })
  let semantic = handoff.semantic_view()
  let stop_tokens = Array::makei(semantic.stop_token_count(), index => {
    semantic.stop_token_at(index)
  })
  let stop_strings = Array::makei(semantic.stop_string_count(), string_index => {
    Bytes::makei(semantic.stop_string_length(string_index), byte_index => {
      semantic.stop_string_byte_at(string_index~, byte_index~)
    })
  })
  let cache_scope = Bytes::makei(semantic.cache_scope_length(), index => {
    semantic.cache_scope_byte_at(index)
  })
  let effective = handoff.effective_limits()
  let request = @inference.GenerateRequest::new(
    protocol_version=@inference.ProtocolVersion::v1(),
    request_id=handoff.request_id(),
    model_identity=handoff.model_identity(),
    input=@inference.Input::from_utf8(prompt[:], inference),
    max_new_tokens=effective.max_new_tokens(),
    context_ceiling=effective.context_ceiling(),
    sampling=handoff.validated_sampling().materialize(),
    sampling_seed=handoff.sampling_seed(),
    stops=@inference.StopConditions::new(
      stop_tokens[:],
      stop_strings[:],
      inference,
    ),
    stream_preference=handoff.stream_preference(),
    deadline=handoff.deadline(),
    cache=@inference.CachePolicy::new(
      @inference.CacheScope::from_ascii(cache_scope[:], inference),
      semantic.cache_permission(),
    ),
    trace=None,
    limits=inference,
  )
  let frame = @framed_wire.RequestFrameBuffer::new(
    @framed_wire.FramedWireLimits::new(inference, max_frame_bytes=4096),
  ).encode(request)
  let bytes : FixedArray[Byte] = FixedArray::make(frame.length(), 0)
  frame.copy_to(bytes, destination_offset=0)
  view.release()
  (bytes, total)
}

///|
fn inbound_text(
  frame : FixedArray[Byte],
  inference : @inference.InferenceLimits,
) -> String raise {
  let request = @framed_wire.RequestFrameBuffer::new(
      @framed_wire.FramedWireLimits::new(inference, max_frame_bytes=4096),
    )
    .load(frame, frame.length())
    .request()
  match request.input() {
    Text(text) => text.text()
    _ => abort("OpenAI inbound produced non-text input")
  }
}

///|
test "deployment accepts its exact alternate name and fixed effort only" {
  let inference = openai_wb_fixture_limits()
  fn body(name : String, effort : String) -> String {
    let value : Json = {
      "model": name,
      "reasoning_effort": effort,
      "stream": false,
      "messages": [{ "role": "user", "content": "x" }],
    }
    value.stringify()
  }
  inbound_expect_json_failure(2, body("model-x", "low"))
  for
    (name, effort, valid) in [
      ("model-x", "low", true),
      ("model-x.flash", "low", true),
      ("model-x.f", "low", false),
      ("model-x.flashy", "low", false),
      ("model-x", "high", false),
      ("model-x", "lo", false),
    ] {
    let ws = inbound_workspace(
      inference,
      1,
      alternate_model=b"model-x.flash",
      fixed_reasoning_effort=b"low",
    )
    let req = inbound_http_view(2, body(name, effort), chunk=1)
    let work = ws.begin(req, @inference.RequestId::new(1UL))
    while work.state() == LunaOpenAIInboundPending {
      ignore(work.progress())
    }
    if valid {
      work.take_view().release()
    } else {
      assert_eq(work.failure(), LunaOpenAICompatInvalid(LunaOpenAICompatJson))
      work.abort()
    }
  }
}
