# DeepSeek 1214 TP2 KV paging

## Dense 70aac838 and 30b037ca

The active eight-lane TP2 plan allows 524,288 prompt positions and a
separate 131,072 output reservation, default 32,768. The full bank uses
2,000 MiB per rank for its eight planes. Seven 39,424-position compact
banks and private side rings add about 1,171 MiB. Wider or checkpointed
turns use the paged path. The historical v24 figures below predate this
stride. Keep the old release's cache root for rollback.

## Contract

The v24 worker implements eight logical sequences on one TP2 pair. Each request retains the input bound of 524,288 positions and an output reservation of up to 16,384. Independent requests do not share state by default. Shared compute time and SSD traffic affect latency. A ninth active request receives 503.

The leader schedules at prompt-chunk and verifier boundaries. A single rank cannot publish or independently activate a prefix. LFV3 checks the width and paging mode on both ranks before the RoCE handshake. Slot identity travels with every verifier and draft operation. Starting a generation, importing its history, sealing, releasing or evicting must complete on both ranks. A broken paired step fails closed. The supervisor must restart the pair together after a fatal transfer error.

## Layout

- Seven compact slots have private storage for 25,088 positions. The scheduler favors them for ordinary requests. The main bank is available for a long request at the same time. A wide lease can use any slot. Private local-attention windows, prediction rings and compressor carry stay on the device.
- A full bank has three half-rate and one full-rate plane for both BF16 compressed values and index keys. A 540,672-position allocation uses 1,320 MiB of values, 330 MiB of keys and 47 MiB of private state per rank. Eight independent full allocations would require 13.26 GiB per rank. The extra compact allocations instead cost about 865 MiB per rank, plus staging, page tags, graphs and host memory.
- The local [LunaCake provider](https://github.com/vectie/lunacake/blob/9f7a52e/internal/nvme/README.md) exports a versioned private ABI. A 64 KiB page holds a whole number of rows. An aligned 512-token boundary falls on a page boundary on all eight planes. Only dirty extents are exported on handoff. Speculative rewinds reload partial pages before any append.
- Prefill restores dense ranges. The next index ranges receive a read-ahead hint before exporting the outgoing dirty pages. During decode with missing value pages, the engine splits the original AOT graph after each of the eight index selections. It reads the real shortlist, deduplicates page ids across verification rows and issues read-ahead hints before loading missing pages into their original offsets. A resident step keeps the single graph. Page fills block the consuming attention stage. No key quantization, top-k change or change to the MTP acceptance policy is involved.

## Private reuse

For an authenticated, exclusively assigned deployment with a single private
grant, set `LUNAFLUX_DEDICATED_PREFIX=1` on the leader to allow automatic
matching when the relay omits its namespace. Leave this unset for shared
services. An explicit relay namespace takes precedence. No request field
can enable this mode. The prefix log counts restored rows, total prompt
rows and the final user segment separately. A tool reply has zero user rows.

With the updated authenticated relay, the worker receives a private
`X-LunaFlux-Cache-Scope` on the authenticated runtime connection. Ordinary
clients submit complete messages. The leader selects the longest retained
checkpoint matching the scope, token IDs and image embeddings. It can extend
an exclusively held prefix on both ranks. A scoped reply reports
`usage.prompt_tokens_details.cached_tokens` and omits the internal identifier.
Set `cache_prompt: false` to skip both lookup and publication. Only the
trusted relay supplies the scope. Never forward this header from a public
request. Unscoped direct calls retain the following explicit protocol.

Set `cache_prompt: true` on a trusted direct runtime request to retain its completed aligned prompt prefix. The server returns an opaque `usage.prompt_cache_key` with the final usage. Treat this capability as private. On the next request, pass it as `prompt_cache_key` alongside the complete input. Invalid, mismatched or expired references recompute. The token ids and all image embeddings crossing the saved prefix must match. The last chunk is always evaluated to generate logits. Check `usage.prompt_tokens_details.cached_tokens` for the reused count. No prompt or handle is emitted to the service log.

The leader reads `LUNAFLUX_PREFIX_CACHE_MIB` at startup. The default is 32,768 MiB per rank, independent of execution width. Each archive costs the sum of occupied plane pages and saved rings, rounded up to MiB. An extension replaces the prior charge. An oversized snapshot skips publication. Space pressure evicts the least recently used archives first. Entries expire 24 hours after publication or successful extension. Lookup updates LRU order only. Active readers keep their own references. By default volumes remain anonymous and expire at worker exit. The opt-in restart path below preserves only scoped checkpoints.

## Activation and rollback

Set `LUNAFLUX_PARALLEL=8`, `LUNAFLUX_NVME=1`, `LUNACAKE_KV_PROVIDER` (absolute path to the verified shared object) and `LUNACAKE_KV_DIRECTORY` (worker-owned local directory, mode 0700) on both TP ranks. Keep the v21 cubin. Allow capacity for active volumes, the configured retention budget and borrowed generations that await release. Do not use a public or shared directory.

Verify `nvme_paging`, `shared_sequence_tokens` and `max_concurrent_requests` at the private model endpoint. Track both machines' available memory and process swap separately. Drain the leader before replacing the two user service drop-ins together. Disable paging on both ranks to restore the compact layout and exclusive long mode. To roll the binary back, restore the saved v23 drop-ins on both machines, reload user systemd, restart the peer first and verify an actual completion on the leader.

## Reproducing the v24 probes

Use the private authenticated TP2 endpoint, fixed tokenizer and temperature zero. Use eight independent streaming requests. For lane index `i = 0..7`, use the decimal start number `N = 121 + i * 100`. Save the SSE bodies as `s0.json` through `s7.json` in a private directory for each run. Strip the private capability field before copying any capture.

| Mode | User message | Output budget |
|---|---|---:|
| short | `Print the integers from N to M in ascending order, each separated by a space. Only the numbers.` with M = N + 39 | 78 |
| cold | `Begin at N. Ignore the filler.\n`, then ` x` repeated 8840 + 5i times, then `\nPrint the 40 consecutive integers beginning at the number from the first line in ascending order, each separated by a space. Only the numbers.` | 16384 |
| warm | Original cold input with its own capability | 16384 |

The two line breaks in the cold input are literal newlines. Use `cache_prompt: true` only to create the cold checkpoints. Submit two warm batches, then present the second capability with the first input and expect zero reused positions. The eight cold requests each exceed the v23 exclusive threshold with their output reservations. Their actual histories fit below 25,088 positions. The explicit checkpoints exercise the large-slot path. A ninth overlapping request returned HTTP 503 and the following batches were admitted.

Run `moon run benchmarks/gpu_pipeline/kv_paging_replay.mbtx DIRECTORY MODE` on the validation host. The replay requires eight distinct sequence IDs, correct counts and exact ordering of all returned integers, the expected termination reason and one final sentinel per lane. The short cap truncates each output after the space following integer 39. Cold and warm runs finish all 40 integers. The short replay passed against both the pre-change and v24 captures. In addition, eight copy requests matched the original serial responses including both token counts and stop reasons. All 12 TP2 objective responses matched the historical outputs including the initial capital in `Water`.

Client first text was observed on unbuffered curl output via file notification, timed from immediately before client startup on the leader. Server decode rate is (completion count minus one) divided by (total minus first) per request, using the median of the eight rates. The counters measure accepted generation only. The first-text measurements include request submission overhead. Both devices reported 121.69 GiB system memory. Use MemAvailable on these unified-memory machines. At the end of all probes, worker VmSwap was 0 and 238,960 KiB respectively. Neither service restarted. The cumulative worker KV read/write counters include the Linux page cache and must not be reported as physical SSD traffic.

See the [measured model card](DEEPSEEK_1214_MODEL_CARD.md) for timings. The one cold full-length prefill was interrupted on request before any output. No eight-way maximum-length run followed. Do not extrapolate the counting throughput, capacity under eight unrelated full histories, or general model accuracy from these samples.

## Service restart with LFV5 and LCKV2

Upgrade the two ranks and the AOT image together. Configure the LCKV2
provider with a private per-rank tmpfs directory in `LUNACAKE_KV_RUNTIME`
in addition to the existing NVMe directory. In a systemd user unit use
`RuntimeDirectoryPreserve=yes` for that private directory. Grant exclusive
access to one worker. Rotate both directories on a change of deployment
owner. Keep the relay authorization scope stable during a worker restart.

At SEAL, the leader sends the peer the digest of the completed prefix,
the authenticated scope and the original lease metadata. No prompt or
bearer capability is saved. Each rank binds its grant to the local rank,
sorted model manifest, tokenizer, lane geometry, protocol and cubin digest.
LunaCake retains encrypted extents and publishes a tmpfs record. An
extension invalidates its old record before changing the volume.

At startup each rank verifies stored pages and its own domain. The leader
offers the peer one fingerprint per candidate. Both sides discard missing
or mismatched halves. Only the leader can admit an unexpired grant within
the current storage budget. Recovered records preserve their publication
or extension expiry and last sealed LRU stamp. Read-only hits update LRU
in memory. Restart invalidates the residency tags, so first use still has
to copy bytes and compute the prompt tail. A machine reboot, lost runtime
directory, protocol change or incompatible AOT image gives a cold start.

Measure `KV restart` separately from model startup and per-request
`first_ms`. Monitor `restored` on both ranks and `reused` on the next
real request. Roll back the service, image and provider together after
draining the leader. The default anonymous ABI remains supported.

[Two-rank cold and restart measurements](DEEPSEEK_1214_RESTART.md)
