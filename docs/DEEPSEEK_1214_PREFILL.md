# DeepSeek 1214 TP2 prefill and public reuse

## Why eight clients waited about 196 seconds

One TP2 graph uses **both** GPUs. Eight admitted sequences have separate histories, with one model executor and one TP link. In v24, each 512-row pass returned to the back of the step queue. Each input required 17 full passes and a final partial pass. That put about 136 full passes ahead of the first eight final partial passes. A fast first HTTP byte or an SSE comment can precede the first actual answer by minutes.

The control run used eight distinct first lines, 8,883–8,918 input positions each, a 16,384-token reservation and 79 accepted tokens each. Total input was 71,204 positions. All requests opted into creating independent checkpoints. Use the [cold and warm fixtures](DEEPSEEK_1214_PAGING.md#reproducing-the-v24-probes) and the same temperature-zero, unbuffered streaming client. A client timestamp is relative to one common start just before curl launches all eight transfers. Server execution time includes host setup inside the step, both ranks, data movement and checkpoint publication. The remainder includes contention, admission to the prefill turn and other time outside the step. These counters are wall time, not GPU-only timings. The v24 baseline did not expose this breakdown.

## What changed

- A FIFO prefill turn spans multiple chunks. Rotate after 16,384 positions or 30 seconds at a chunk boundary. One-chunk requests, including many cache hits, bypass that queue. The existing step lock still serializes actual peer exchanges. Waiting streams emit comments every 15 seconds.
- The first candidate let every chunk compete with one decode step. It improved time to first text, but the first request took 68.42 seconds to complete. Its median decode rate fell to 1.82 tokens/s. The deployed scheduler grants ready decoders up to the time used by the most recent full prefill chunk, bounded by the heartbeat interval. An idle notification returns unused time immediately. Cancellation and early completion release both the prefill turn and the count of active decoders.
- Up to 16,384 visible input positions, the second index stage and the layer-20 block selection would return immediately. The planner omits these launches and narrows the grid-stride scoring grid on large prefill stripes. Graph identities include the direct/refinement choice. No keys are omitted. The reductions, shortlist order, expert selection, MTP policy and CUDA image are unchanged. The end-to-end comparison includes both scheduling and grid changes. It does not isolate any single kernel's speedup.

## Serving and rollback

Both ranks use the same worker build and the existing [LunaCake paging provider](DEEPSEEK_1214_PAGING.md). Drain requests and change the service drop-ins together, starting the peer first. Both previous drop-ins remain available in the model directory. A worker restart invalidates prompt handles. No API key rotation is needed.

The [LunaNexa grant](https://github.com/vectie/lunanexa/commit/9050001ffca709c7645423a32c1074d1928b660a) explicitly advertises `supports_prompt_cache` only when enabled. Send `cache_prompt: true` with the first request. Keep `usage.prompt_cache_key` private. Resubmit the full messages and that value as a top-level `prompt_cache_key`. Inspect `usage.prompt_tokens_details.cached_tokens` in the JSON reply or the final usage frame. A handle is a reuse hint, never authorization. The worker checks the full saved token and image prefix. To disable public reuse, remove the capability on the grant. The previous controller host directory and rollout revision remain available.


## Measured comparison

2026-12-21. Two GB10 Sparks, TP2 over RoCE. Same v21 CUDA image, model, tokenizer, speculative decoding, output cap and cache-creation flag. Each request used an independent prompt. Cached positions were zero in every cold run. The deployed pair was drained before upgrades. Runs were grouped by binary to limit production reloads. No hardware profiler ran alongside the trials.

| Trial | First text min s | Median s | Last first text s | Batch s | Per-stream decode median tok/s | Batch tok/s | Leader KV reads MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| base25a | 183.75 | 196.06 | 199.03 | 209.53 | 5.90 | 3.02 | 4803.44 |
| base25b | 191.15 | 195.22 | 197.97 | 208.21 | 6.11 | 3.04 | 4803.50 |
| new25a | 24.51 | 113.94 | 204.69 | 206.21 | 1.82 | 3.06 | 3386.56 |
| final25a | 24.53 | 114.20 | 204.35 | 205.42 | 32.67 | 3.08 | 27.75 |
| final25b | 24.68 | 114.23 | 204.37 | 205.42 | 33.38 | 3.08 | 21.88 |

The base trials used v24. The new trial was the rejected scheduling candidate. Only the final trials used v25b. See the [sample vectors](DEEPSEEK_1214_PREFILL.json) for per-input timing, sampled memory minima, deployed image identities and public checks. No personal prompts, credentials or private cache handles are included.

Each run contains 632 output tokens. Batch throughput counts those tokens once and divides by the slowest request's duration including prefill. The decode column excludes time before a request starts generating but includes contention during generation. It is a per-stream statistic. Different streams enter decode at different times. Never multiply this rate by eight. Leader KV reads are differences of logical restore counters, including OS page cache. Physical storage bandwidth was not measured. MemAvailable is sampled at two-second intervals per machine.

The scheduling change brings earlier answers at the cost of a later first token for the last request. It reduces repeated activation and page traffic. Identical-length prompts still need nearly the same amount of model work. Full-length and dense-document behavior were outside this run.

The average of two cold-run medians fell from 195.64 s to 114.21 s. The first reply moved from 187.45 s to 24.60 s and the last first text moved from 198.50 s to 204.36 s. All eight finished in 205.42 s on average, down from 208.87 s. In the last trial the final sequence needed 24.56 s of prefill service and 179.56 s outside that service. One executor still has to process all 71,204 positions. A further cut in batch time requires faster model execution or less unique input.

## Regression checks

| v25b direct probe | Cached positions per request | Median first text s | Last completion s | Batch tok/s |
|---|---:|---:|---:|---:|
| Eight warm, first replay | 8,704 | 3.80 | 16.62 | 38.03 |
| Eight warm, second replay | 8,704 | 4.13 | 16.91 | 37.37 |
| Eight short, 27 input and 78 output | 0 | 1.02 | 8.63 | 72.34 |

Each warm request used its own handle from final25b. Both cold controls, both released cold runs, both warm runs and the short run passed the eight-stream exact replay. The intermediate candidate also passed. Eight independent copy requests matched serial text, finish reason and both usage counts. The 12 historical TP2 objective outputs matched exactly, including the original capitalization of Water. Two concurrent retrieval requests with 1,136 and 16,646 input positions returned their own original identifiers and the correct country in 4.46 and 51.22 seconds. The larger request crosses the direct-index boundary. These are targeted checks on synthetic prompts. They do not establish accuracy across arbitrary long documents.

## Public HTTPS validation

The previous enterprise relay discarded the save option. The worker returned no handle through the relay. Under revision 298 the authorized public model advertises the feature and anonymous access returns HTTP 401. Each probe below sent 2,366 input tokens and received four output tokens. Durations measure completion at the client, including the public network.

| Request | Cached tokens per prompt | Single client s | Eight clients, last completion s |
|---|---:|---:|---:|
| JSON save | 0 | 6.51 | 50.38 |
| Same messages and individual handles | 2,048 | 1.31 | 9.02 |
| Changed question at end, SSE | 2,048 | 1.44 | 9.09 |
| Changed first-line identifier | 0 | 6.34 | — |

The eight clients used distinct identifiers and one existing enterprise grant. All 24 responses returned HTTP 200 with the correct identifier and country. Each final SSE stream emitted exactly one completion sentinel. Changing the capital in the final question changed the country, which distinguishes prefix reuse from replaying a stored answer. The eight-client case tests separate histories within one authorized account. It does not simulate eight unrelated tenants.
