# Offline Qwen3 text batches

Build on the designated host using
`moon build --target native --release --deny-warn cmd/qwen3_tokenize`.
Invoke the executable with three file paths, in order, for the Qwen3
tokenizer document, request JSON and a new result JSON. This is a
one-shot CPU command with no model weights, service, GPU or Python process.

```json
{"format":"lunaflux.qwen3-text.v1","texts":["hello","世界"]}
```

The result has format `lunaflux.qwen3-ids.v1`. Its `ids` member contains
one array of token IDs per string in the same order. Lines are independent.
There is no truncation, chat prompt, padding or automatic special token
insertion. Explicit special tokens in the input are recognized. A request
may contain up to 128 strings, each up to 128,000 UTF-8 bytes, with up to
262,144 output IDs per row and 4,194,304 total. The input JSON limit is
32 MiB and the tokenizer must have the 151,669-entry Qwen3 vocabulary.
The process refuses an existing output, malformed requests and unsupported
tokenizer profiles. Its parser label is local to this short-lived process.
No caller should use it as model or cache identity.
