# DeepSeek 1214 · Mixed prefill and resident follow-ups

## What changes

The v26d worker let a single remaining block go straight to the device step lock. With 513 uncached positions a request instead waited behind every earlier multi-block prefill, each entitled to 16,384 positions or 30 seconds per turn. A prompt with a very large verified prefix can still miss the one-block cutoff. The local gateway and the TP2 executor have separate queues.

The v27b leader makes this decision after the private cache lookup and the two-rank START exchange. It keeps one ticket per active multi-block lane. At a completed block boundary, a continuation can overtake the oldest ticket if its restored prefix exceeds its original suffix, that suffix fits in the direct attention span, and the remaining work is strictly shorter. Choose the shortest qualifying suffix, breaking ties by ticket. Empty and mismatched handles get no preference. Single-block admission, normal FIFO ordering and the eight-slot limit stay unchanged.

- Only a completed peer step may be interrupted. The interrupted owner keeps its ticket, remaining turn allowance and packing counters. A borrowed block updates the waiting lane's outstanding row count. A resumed owner cannot be borrowed mid-history.
- Charge bypassing blocks against one shared allowance of 16,384 rows or 30 seconds of measured work. Once exhausted, advance the oldest lane before another bypass. A block can overshoot the time budget. This is a bound on bypass work, not a client latency guarantee.
- A task removes its ticket on normal release or cancellation. SSE heartbeats continue while waiting. A disconnected upstream client that an intermediary keeps connected can still occupy a lane until the worker observes the disconnect.
- No changes to CUDA graphs, attention, TP protocol, sampling, quantization, lease validation or LunaCake storage. The queue uses fixed arrays allocated at startup and scans at most eight records per block. No prioritization field is accepted from the client.

## Completion and reuse

The initial v27 attempt failed. I returned its first tool call after 22.351 seconds, with the same arguments as on v26d. F immediately received HTTP 503. I had already sent the terminal SSE marker while its deferred KV release was waiting for the peer and the host slot was still held. The benchmark abandoned the batch. That incomplete run is excluded from the completed pairs. There was no client retry.

In v27b, generation streams the deltas and returns the last frame to the handler. Before sending that frame and `[DONE]` (or a non-streaming response), it releases the prefill ticket, finishes the KV transaction and returns the lane. A genuinely full service still rejects overflow. The first-completion test exercises this boundary without sleeping before the ninth request.

## Workload

The [resident replay client](../benchmarks/gpu_pipeline/resident_replay.mbtx) uses the private HTTP worker on the leader. Inputs are individual real MoonClaw questions with their system messages and tool schemas. The five follow-ups include recorded tool calls and their results. This is a replay of the model step. It excludes the wider session history, MoonGate transport, side effects, live search, selection and publication. No replay result enters the residents' memories. A returned tool call measures the time to the next research action, not the completion of a research project.

Use a restricted directory with an `inputs.json` array of nine objects. Each object contains `agent`, a streamed chat `body` and optionally `seed` containing an earlier version of the same chat with `cache_prompt` enabled and a one-token output budget. Provision `LUNAFLUX_RUNTIME_TOKEN` via the service environment. Never include secrets in arguments. Run the client on the same host as the leader with the directory and comma-separated fresh run labels as arguments. The binary used for the trials was cross-compiled from the MoonBit script body on the build host using the repository's pinned async dependency. Keep answer files private and compare their bytes by actor. The shareable timing record excludes text, tool arguments, service keys and cache handles.

1. Load matching workers on both GB10s. Verify the running executable, v26 AOT image, RoCE startup, eight lanes, NVMe paging and paired prefill. Disable new research dispatch during replay. Do not interleave independent GPU benchmarks.
2. Save I, D, G, A and H prefixes separately before timing. The seed phase repeats after each restart. Reuse those same five handles for consecutive runs on the same process. B, C, E and F never request cache reuse. Verify cached position counts per actor in every trial.
3. Submit B, C, E, I, D, G, A, H at 300 ms intervals. F is the ninth resident and submits at the first completion. This is a closed eight-slot workload. The timing of F therefore depends on prior completions. Count it from burst start for whole-group efficiency. The gate avoids a deliberate slot-overflow error, and does not measure nine simultaneous GPU streams.
4. Use unchanged greedy generation, speculation, tool definitions, stream mode and 1,024-token output cap. Compare complete text, function names, arguments, stop reason and generated length, excluding per-request identifiers. Check the number of admissions and balance of paired and borrowed work.
5. Measure the first nonempty content or tool-call delta at the client. A tool call is emitted after validation. Record the server's first generated token separately. Its `wait_ms` excludes measured prefill work but includes admission-to-prefill overhead, decode sharing and lock waits. It does not measure MoonGate wait or time outside the service. Pair the server reports with the SSE request lane and measured first token, then check prompt and output counts. Avoid comparing client send stamps with clocks from other hosts.

## Measured on 2026-12-22

The completed sequence was v26d, v27b, v27b, v26d, v26d, v27b. There was also the failed v27 attempt after the first control. For each version two bursts were first after seeding and one was second on the same process. The leader and peer used unchanged GPU code and service settings. The control and candidate each handled three bursts of 61,231 input positions (35,840 cached) and 1,410 generated tokens per burst. No borrowed or paired rows were recorded in this mix. Each of the 27 candidate results matched the corresponding control, including canonical response bytes and accepted and proposed counts.

Seconds per burst. The first three timings are medians over five follow-ups. The final time includes all nine requests from the first submission to the last completed stream. The minute column counts completed model steps across all residents by 60 seconds.

| Worker | Run | First usable | Server wait | First token | By 60 s | All done |
|---|---|---:|---:|---:|---:|---:|
| v26d | base1 | 74.371 | 53.736 | 60.729 | 2 | 110.491 |
| v27b | hit1 | 37.661 | 18.950 | 22.977 | 4 | 110.383 |
| v27b | hit2 | 38.529 | 19.518 | 23.631 | 4 | 110.476 |
| v26d | base2 | 74.220 | 53.609 | 60.603 | 2 | 110.219 |
| v26d | base3 | 74.191 | 53.790 | 60.733 | 2 | 110.068 |
| v27b | hit3 | 37.893 | 19.137 | 23.172 | 4 | 110.613 |

Pooling 15 follow-ups per version, median client latency fell 48.9% and median server wait fell 64.4%. Median charged compute was 4.034 vs 4.035 seconds. All five tool continuations improved. Three per burst finished in the first minute, up from zero. Across all 27 requests per version, median client latency was 66.386 vs 44.087 seconds and mean submission-to-completion time was 71.496 vs 57.462 seconds.

| Agent | Restored / input | First usable v26d → v27b (s) | Wait v26d → v27b (s) | Done from burst start v26d → v27b (s) |
|---|---:|---:|---:|---:|
| I | 2,560 / 3,548 | 62.132 → 22.412 | 47.926 → 8.001 | 63.033 → 23.386 |
| D | 8,704 / 9,920 | 66.386 → 30.117 | 49.815 → 13.045 | 67.588 → 31.399 |
| G | 9,216 / 10,488 | 80.018 → 37.893 | 61.803 → 19.137 | 81.522 → 39.469 |
| H | 7,680 / 9,906 | 74.220 → 61.877 | 53.736 → 38.847 | 76.325 → 63.983 |
| A | 7,680 / 10,484 | 88.799 → 71.677 | 66.268 → 48.953 | 90.603 → 73.482 |
| B | 0 / 2,950 | 8.496 → 8.496 | 0.001 → 0.000 | 44.027 → 41.995 |
| C | 0 / 8,083 | 108.467 → 96.909 | 74.053 → 61.112 | 108.768 → 97.209 |
| E | 0 / 2,949 | 26.161 → 44.087 | 9.829 → 27.616 | 53.643 → 67.480 |
| F | 0 / 2,903 | 53.493 → 80.606 | 44.937 → 72.127 | 110.219 → 110.476 |

Rows report three-run medians. F is submitted roughly 21 seconds earlier on v27b because the first lane becomes available earlier. E and F wait longer after submission. Cold median first usable time rose from 39.784 to 62.212 seconds. Overall mean burst duration was 110.259 vs 110.491 seconds, or 4.90 vs 4.89 completed model steps per minute. The change advances the next evidence requests without an observed throughput gain. Retain v27b for this workload. These trials do not test full-length contexts, sustained saturation, a profit signal or research quality.

## Verification and operations

- The native warning-denied check passed, including a separate check of the replay script. All 38 focused service, lease, pager, KV store and sequence-slot tests passed. The new tests cover the verified suffix rule, ticket preservation, stable selection, both bypass limits, cancellation and lane reuse. The actual ninth-request handoff was exercised on the pair.
- The native suite passed 5,712 of 5,722 cases. The control passed 5,708 of 5,718. The same ten GLM expert transport and packed execution failures have identical diagnostics. The broad boundary and CUDA ABI scripts also fail on the control, including stale source and telemetry checks, PCRE2 availability and oversized files. The existing chat file grew from 567 to 597 lines. The OCI packaging checks passed. These results do not qualify the entire repository for release.
- Deploy matching executables, retain the v26 CUDA image and LunaCake provider, drain requests and start the peer before the leader. For rollback, remove the v27b worker override on both hosts and return to the v26d pair. Restarting invalidates issued handles. Always compare actual running executable digests on both ranks with the [timing record](DEEPSEEK_1214_TURNS.json).
