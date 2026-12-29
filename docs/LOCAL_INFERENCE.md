# Unified local inference v1

Run one native `cmd/local_inference` process per workstation. The service owns
local model names, bounded HTTP admission and streaming, not fleet placement.
It listens on IPv4 loopback only. Applications use one port and choose a model
by ID. No application code, device handles or deployment credentials cross
the process boundary.

| Interface | Contract |
| --- | --- |
| GET /healthz | process liveness |
| GET /readyz | worker probes; 503 when any configured model is unavailable |
| GET /v1/models | configured aliases, capabilities and backend kind |
| POST /v1/chat/completions | text / inline images, JSON or SSE |
| POST /v1/responses | explicitly enabled Responses workers, JSON or SSE |
| POST /v1/audio/transcriptions | multipart file and model, buffered JSON |

Metal uses preloaded llama.cpp workers (including GGUF projectors) and
checks their advertised model IDs. CUDA uses existing standalone LunaFlux
OpenAI listeners, including chat-only sessions. Clients retain ownership
of bearer authentication. A worker is never selected from a URL in a request.
Hardware configuration is an operator assertion: check actual accelerator
use in the worker, not just the front-end process.

This is an outer adapter, not new native Metal kernels or a change to
the CUDA model loader. No fallback across workers or remote forwarding.
Do not install it on managed nodes, reuse management credentials, or
replace a LunaNexa deployment target with this listener. Existing service
executables, default ports, drain, admission and deployment remain unchanged.

## Deployment

Build `moon build --target native --release cmd/local_inference`, then run
`local_inference /absolute/path/to/routes.json`. Use a process supervisor
on the workstation, not the managed-node image. Example (replace worker
ports and model IDs with the ones on that workstation):

```json
{
  "version": 1,
  "port": 18730,
  "routes": [
    {"id":"transcription","backend":"metal","port":18731,"model":"qwen3-asr-1.7b","apis":["transcription"]},
    {"id":"translation","backend":"metal","port":18732,"model":"index-translate-2b","apis":["chat"]},
    {"id":"chat","backend":"metal","port":18733,"model":"vision-local","apis":["chat"]},
    {"id":"vision","backend":"metal","port":18733,"model":"vision-local","apis":["chat"]},
    {"id":"decoder","backend":"cuda","port":19000,"model":"decoder-local","apis":["chat","responses"]},
    {"id":"session","backend":"cuda-session","port":19001,"model":"model-x","apis":["chat"]}
  ]
}
```

Use only the rows supported on the machine. `cuda` checks the standalone
worker's `/readyz`; `cuda-session` checks connectivity only and reports
`connected`, not model readiness. For Metal, first use and readiness check
`/v1/models` for an exact match and, for speech, audio input. Failed
requests clear the cached check. A server restart or routing change
requires another acceptance request. This service does not load GGUFs,
supply a CUDA speech engine, detect GPU offload or download weights.

Clients send JSON with the alias in `model`, or multipart with one `model`
and one `file`. Only that field changes; responses retain the actual worker
identity. Use the worker's own sampling options. The service forwards
an optional request-scoped Bearer header to the selected worker only.
No browser origins, LAN binding, service credentials or cross-host failover.
Use on a trusted single-user workstation. Liveness, model list and readiness
do not require credentials. Never supply managed-runtime credentials.

Body and buffered reply limit: 4 MiB each. Up to 32 connections and four
in-flight calls per alias, 120 s after request headers. SSE forwards chunks
immediately. Worker errors keep the status without the upstream error body.
Check the per-alias counters on `/v1/models` before and after a completion;
they reset on restart. A successful connection is not a quality test.
Use a media fixture for speech and vision and wait for a first delta *before*
completion when testing streaming.
