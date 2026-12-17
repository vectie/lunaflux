///|
/// Each input is a fresh Qwen3 user turn, with thinking disabled. Only the
/// template can introduce control tokens.
fn chat_ids(
  t : @tokenizer.TokenizerSpec,
  prompt : String,
) -> Array[Int32] raise {
  fn encode(
    text : String,
    policy : @tokenizer.SpecialTokenPolicy,
  ) -> Array[Int32] raise {
    t.encode_text(
      text,
      special_policy=policy,
      output_limit=4096,
      truncation=RejectOverflow,
    ).token_ids
  }
  let ids = encode("<|im_start|>user\n", Allow)
  ids.append(encode(prompt, Reject))
  ids.append(
    encode("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", Allow),
  )
  ids
}

///|
async fn event(
  tcp : @socket.Tcp,
  buf : FixedArray[Byte],
  decoder : @framed_wire.EventFrameBuffer,
) -> @inference.StreamEvent {
  let mut offset = 0
  let mut size = 16
  while offset < size {
    let n = tcp.read(buf, offset~, max_len=size - offset)
    guard n > 0 else { fail("EOF during event") }
    offset += n
    if offset == 16 {
      size = buf[12].to_int() |
        (buf[13].to_int() << 8) |
        (buf[14].to_int() << 16) |
        (buf[15].to_int() << 24)
      guard size >= 16 && size <= buf.length() else {
        fail("invalid event length")
      }
    }
  }
  decoder.load(buf, size).event()
}

///|
async fn generate(
  addr : @socket.Addr,
  model : @spec.ModelIdentity,
  t : @tokenizer.TokenizerSpec,
  prompt : String,
  id : UInt64,
) -> Json {
  let start = @async.now()
  let ids = chat_ids(t, prompt)
  let limits = @inference.InferenceLimits::new(
    max_text_bytes=1,
    max_input_tokens=4096,
    max_new_tokens=256,
    max_context_tokens=4352,
    max_token_id=151935,
    max_stop_token_ids=1,
    max_stop_strings=1,
    max_stop_string_bytes=1,
    max_trace_bytes=1,
    max_cache_scope_bytes=32,
    max_decoded_delta_bytes=4096,
    max_deadline_millis=60000UL,
    max_top_k=151936,
    max_temperature=2.0,
  )
  let request = @inference.GenerateRequest::new(
    protocol_version=@inference.ProtocolVersion::v1(),
    request_id=@inference.RequestId::new(id),
    model_identity=model,
    input=@inference.Input::from_token_ids(ids[:], limits),
    max_new_tokens=256,
    context_ceiling=ids.length() + 256,
    sampling=@inference.SamplingParameters::greedy(),
    sampling_seed=@inference.SamplingSeed::new(1UL),
    stops=@inference.StopConditions::new([151645], [], limits),
    stream_preference=TokenIdsStreaming,
    deadline=@inference.DeadlineBudget::from_milliseconds(60000UL, limits),
    cache=@inference.CachePolicy::new(
      @inference.CacheScope::from_ascii(b"qwen3-replay", limits),
      Disabled,
    ),
    trace=None,
    limits~,
  )
  let wire = @framed_wire.FramedWireLimits::new(limits, max_frame_bytes=1048576)
  let frame = @framed_wire.RequestFrameBuffer::new(wire).encode(request)
  let bytes = FixedArray::make(frame.length(), b'\x00')
  frame.copy_to(bytes, destination_offset=0)
  let data = Bytes::makei(bytes.length(), i => bytes[i])
  let tcp = @socket.Tcp::connect(addr)
  defer tcp.close()
  let mut offset = 0
  while offset < data.length() {
    let n = tcp.write_once(data, offset~, len=data.length() - offset)
    guard n > 0 else { fail("request write stalled") }
    offset += n
  }
  let decoder = @framed_wire.EventFrameBuffer::new(wire)
  let buf = FixedArray::make(decoder.capacity(), b'\x00')
  guard event(tcp, buf, decoder) is Accepted(_) else {
    fail("request rejected")
  }
  let out = []
  let mut first = -1L
  for ;; {
    match event(tcp, buf, decoder) {
      Token(tok) => {
        guard tok.position() == out.length() && out.length() < 256 else {
          fail("invalid token sequence")
        }
        if out.is_empty() {
          first = @async.now() - start
        }
        out.push(tok.token_id())
      }
      Usage(_) => continue
      Completed(done) => {
        let usage = done.final_usage()
        // The native service accounts for the sampled stop ID, but withholds
        // it from the visible token stream.
        let stopped = done.finish_reason() == StopSequence
        let sampled = out.length() + (if stopped { 1 } else { 0 })
        guard usage.input_tokens() == ids.length() &&
          usage.output_tokens() == sampled &&
          done.finish_reason() != Cancelled else {
          fail("inconsistent completion")
        }
        let answer = t.decode_text(out[:], special_policy=Skip)
        return {
          "input": usage.input_tokens(),
          "output": usage.output_tokens(),
          "ttft_ms": first,
          "elapsed_ms": @async.now() - start,
          "stopped": done.finish_reason() == StopSequence,
          "answer": answer,
        }
      }
      Failed(err) => fail(err.code().as_string())
      Accepted(_) => fail("duplicate acceptance")
    }
  }
}

///|
async fn main {
  let args = @env.args()
  guard args.length() >= 7 && args[1].has_prefix("127.0.0.1:") else {
    fail(
      "expected 127.0.0.1:port content_sha256 plan_sha256 tokenizer.json tokenizer_sha256 prompt.txt ...",
    )
  }
  let addr = @socket.Addr::parse(args[1])
  let model = @spec.ModelIdentity::new(
    @spec.ContentDigest::from_sha256(args[2]),
    @spec.PlanDigest::from_sha256(args[3]),
  )
  let bytes = @fs.read_file(args[4]).binary()
  guard @crypto.bytes_to_hex_string(@crypto.sha256(bytes)) == args[5] else {
    fail("tokenizer differs from the verified deployment")
  }
  let t = @json_reader.parse_bytes(
    bytes,
    digest=@tokenizer.TokenizerDigest::parse(args[5]),
    limits={
      max_input_bytes: 33554432,
      max_output_tokens: 4096,
      max_decoded_bytes: 33554432,
      max_vocab_entries: 151936,
      max_merge_rules: 151936,
      max_token_bytes: 4096,
      max_special_tokens: 512,
    },
    max_bytes=33554432,
    max_depth=128,
  )
  for i in 6..<args.length() {
    let prompt = @fs.read_file(args[i]).text()
    let result = @async.with_timeout_opt(60000, () => {
      generate(addr, model, t, prompt, i.to_uint64())
    })
    guard result is Some(row) else { fail("request timed out") }
    println(row.stringify())
  }
}
