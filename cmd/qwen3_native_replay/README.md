# Replay Qwen3 turns against an isolated native listener

This client exercises the BF16 Qwen3-0.6B greedy profile. Launch an admitted
native-framed-v1 service on loopback first. Supply the content and plan from
the verified release and the tokenizer digest from its approved manifest.

```sh
moon run cmd/qwen3_native_replay --target native --release -- \
  127.0.0.1:25061 "$CONTENT" "$PLAN" "$MODEL/tokenizer.json" "$TOKENIZER_SHA" \
  coding.txt analysis.txt
```

Each UTF-8 file supplies one trusted local user turn. Use a fresh process
per batch, with no concurrent client sharing the same listener. The template
disables thinking. Cache reuse is off. The profile allows 4096 prompt tokens
including wrappers, 256 generated tokens and a 60 second request timeout.
The model config must cover the actual request. The client sends a token
stop for the assistant turn terminator. The terminal usage counts the sampled
stop, while the visible text omits it. A token limit yields stopped=false.

Each JSON line carries input/output usage, TTFT and elapsed milliseconds,
stop status and the answer. Timers include tokenization, loopback transport
and inference. They exclude process setup, tokenizer loading and prompt file
I/O. Keep results private when replaying private data. This is a measurement
client, with no provider registration or automatic routing.
