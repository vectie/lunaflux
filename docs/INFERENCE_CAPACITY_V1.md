# Inference capacity v1

This private HTTP contract covers one execution instance. Use the same
authenticated origin and cache scope as inference. Do not expose either
endpoint at the public API. Unknown fields are additive. The engine never
sees an account, API key, billing identity, conversation text in telemetry,
or priority policy.

## GET /status

Return a current snapshot with `capacity_version: 1`. Counts are integers.
Use the local receipt time for freshness. Never add queued work a second time.

| Field | Meaning |
| --- | --- |
| active_lanes, max_lanes | Reserved physical sequences and configured width |
| queued_lanes | Occupied lanes waiting for prefill execution |
| active_decoders | Sequences in the decode phase |
| remaining_prefill_tokens | Outstanding prefill rows after actual restoration, including waiting work |
| prefill_tokens_per_second | Measured rate for this instance, null before measurement |
| kv_used_tokens, kv_capacity_tokens | Logical live sequence positions and total logical capacity, including paged backing. Not GPU bytes or retained idle archives |
| kv_reserved_tokens | Live prompt plus output ceilings used for admission |
| estimated_wait_ms | Approximate outstanding prefill time. Null when there is work but no rate |
| waiting_for_lane | Optional count of engine waiters, absent means zero |

## POST /v1/chat/estimate

Send the same model and chat body, bearer and optional opaque
`X-LunaFlux-Cache-Scope` as for generation. Return the status snapshot plus
`prompt_tokens`, `cached_tokens`, `uncached_tokens`, `user_tokens` and
`output_budget`. Count only a complete restorable checkpoint in the caller's
scope. Do not refresh its lease, admit a lane, touch GPU state or generate.
Estimates may change before execution. Errors use the same validation as chat.
Treat unavailable estimates as unknown cost. Never infer cache hits from
client assertions or a shared prompt cache key.

## Dispatch

The caller owns bounded fair waiting and cancellation. The worker retains
physical admission and chunk scheduling. A trusted relay can request
`X-LunaFlux-Admission: immediate` to avoid a second host queue. Return 503
before starting a reply if capacity is unavailable. Never replay a partially
started reply. On disconnect stop at the next safe paired execution boundary.
`X-LunaFlux-Session` is an optional scoped scheduling hint, independent of
cache identity. Omit it when the client supplies no reliable conversation ID.

## Optional scoped boundary

After transport authentication an approved template namespace may be
supplied alongside the private owner. Tokenize once per estimate or
generation and bound the template at the aligned start of the first user
message. Unreviewed static segments stay with the private owner. No text
or tool definitions are promoted from user content. An exact prefix digest
under that scope becomes the optional internal `cold_prefix` coordination
handle. Only active published handles appear in `sealed_prefixes`. Never
log or expose them to clients. Images and forced closing instructions
remain outside this coordination path.

The per-rank internal storage report distinguishes byte traffic, retained
pages, temporary tail pages and evicted pages with readers. Indexed cold
entries count towards the reservation, but not a hit, until both ranks
verify them. Reuse counters apply to the logical request on the leader.
