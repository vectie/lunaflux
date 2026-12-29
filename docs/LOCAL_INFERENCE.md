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
