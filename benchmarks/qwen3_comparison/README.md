# Qwen3-0.6B benchmark tools

Build the MoonBit verifier from the repository root on the approved host.
The native release binary is required by the standalone LunaFlux and
llama.cpp benchmark launchers and the c32 benchmark preparation script.

```sh
moon build --target native --deny-warn --release benchmarks/qwen3_comparison
tool="$PWD/_build/native/release/build/benchmarks/qwen3_comparison/qwen3_comparison.exe"
scripts/validate-qwen3-comparison-harness.sh
```

The former three- and four-engine launch matrix is closed. The CLI has no
external campaign, restart, provisioning, GPU sampling or publication mode.
None of its packages are imported by the production request path. All
commands except `quick` work entirely offline.

## Verify model inputs

```sh
"$tool" inventory ABS_MODEL_ROOT ABS_INVENTORY INVENTORY_SHA256
"$tool" admission ABS_MODEL_ROOT ABS_RECEIPT#sha256=RECEIPT_SHA256
```

The first command authenticates the entire model tree against a separate
canonical inventory, including nested and hidden files. It rejects symlinks,
special files, changed bytes and missing or extra files. The second validates
a pinned canonical `lunaflux.qwen3-model-admission.v1` receipt and its exact
source root without reading weights again. The receipt is an input.
The tool cannot mint new deployment authority.

## Prepare a local chat corpus

Supply at least 32 distinct IDs for each of `decode` and `prefill` as shown in
[the message template](config/messages.template.jsonl). Use text-only system,
user and assistant messages. The renderer implements the generation-prompt,
no-tool path in [Qwen3-0.6B revision c1899de](https://huggingface.co/Qwen/Qwen3-0.6B/blob/c1899de289a04d12100db370d81485cdf75e47ca/tokenizer_config.json).
Its chat template SHA-256 is
`a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8`.
Unrecognized templates fail closed. The tool validates all supplied file
digests, compares full-string encoding with direct ChatML token assembly,
and verifies the decoded prompt before publishing the workload. These checks
use the same tokenizer. They do not constitute independent model validation.

```sh
"$tool" corpus --model-root ABS_MODEL_ROOT \
  --config-sha256 CONFIG_SHA256 --tokenizer-json-sha256 TOKENIZER_SHA256 \
  --tokenizer-config-sha256 TOKENIZER_CONFIG_SHA256 \
  --chat-template-sha256 TEMPLATE_SHA256 \
  --messages ABS_MESSAGES_JSONL#sha256=MESSAGES_SHA256 \
  --output ABS_NEW_WORKLOAD_JSONL
"$tool" workload ABS_WORKLOAD_JSONL#sha256=WORKLOAD_SHA256
```

Use canonical absolute paths, lowercase SHA-256 and a fresh output filename.
The corpus and workload limits are 16 MiB each. No weights or live engines
are needed for these commands.

## Review existing evidence

```sh
"$tool" declaration ABS_CAMPAIGN_JSON#sha256=CAMPAIGN_SHA256
"$tool" review ABS_CAMPAIGN_JSON#sha256=CAMPAIGN_SHA256 \
  ABS_WORKLOAD_JSONL#sha256=WORKLOAD_SHA256 ABS_ARCHIVE_RAW_DIRECTORY
"$tool" stream lunaflux ABS_CAPTURE_SSE
"$tool" stream llama.cpp ABS_CAPTURE_SSE
```

The declaration check validates the historical v1/v2 profile matrix,
engine order, exact shared inputs, configuration, capacity references,
loopback endpoints and lifecycle policy as data. No declared executable
is invoked. The review requires the original `raw/PROFILE/trial-N-position-P-ENGINE.jsonl`
layout, every Latin-square coordinate and matching case and greedy token
identities. It recreates the fixed input sizes with the seven-token suffix.
Failed, missing or inconsistent records cause a nonzero exit. It reports
descriptive medians and p95 for first-token and total latency and the
per-request median inter-token latency of uncoalesced streams.

Authenticate the raw archive independently before review. The tool cannot
verify process ownership or GPU conditions from JSON alone. The original
summary, trials and lifecycle files retain the historical bootstrap intervals,
throughput, memory and process evidence. Review does not reconstruct these
from request timings or issue a speed claim. Old restart and staged campaign
recovery are unavailable. A result can never establish new deployment
qualification. No result for Ollama may be inferred.

## Inspect an already-running local diagnostic bridge

```sh
"$tool" quick http://127.0.0.1:8100/benchmark/v1/token-ids REQUEST_JSON \
  --requests 40 --concurrency 1 --warmups 8 --timeout 120 --expected 92648,4532
```

This explicit diagnostic sends requests to the specified loopback bridge
only. It starts no server. Supplying `--learn-expected` replaces the fixed
expected IDs with one excluded sample for repeatability diagnostics. It is
never an independent correctness reference. Timings exclude warmups and
the learning request. Incomplete or mismatched responses fail the command.
