# DeepSeek 1214 · Two-wave resident replay

## Decision

Deploy **v28c** on the two Sparks. In three clean trials per build it completed 42 model steps in 468.297 seconds versus 540.911 seconds on v27b. Throughput increased **15.5%** with the starting prefixes available. Including the five one-token seeds in each trial, total time fell from 870.671 to 795.386 seconds and throughput increased **9.5%**. Server startup is excluded. The [per-request timing and output digests](DEEPSEEK_1214_INCREMENTAL.json) contain all six scored runs and the intermediate v28b trial.

Most of the saving came from reusing another 7,168 positions after the first tool responses. All five continuations returned usable output sooner. C took about 3.54 seconds longer to deliver its first tool call while processing 2,048 positions for F. F spent about 10 seconds making shared progress during its recorded wait and completed sooner. H waited longer on its second call but had fewer positions left to process. These trade-offs matter for single-client latency. Three trials of one script do not establish a production tail percentile.

Times below are seconds except where units are shown. The five initial hits are a subset of the nine requests.

| Measure | v27b | v28c | Change |
|---|---:|---:|---:|
| Both waves · client first usable | 40.757 | 37.059 | -9.1% |
| Both waves · engine first token | 31.523 | 26.474 | -16.0% |
| Both waves · worker wait | 22.282 | 19.367 | -13.1% |
| Both waves · all finished | 180.527 | 156.089 | -13.5% |
| Nine requests · client first usable | 43.928 | 43.180 | -1.7% |
| Nine requests · engine first token | 35.913 | 35.256 | -1.8% |
| Nine requests · worker wait | 27.628 | 27.005 | -2.3% |
| Nine requests · all finished | 109.802 | 107.542 | -2.1% |
| Five initial hits · client first usable | 37.585 | 37.044 | -1.4% |
| Five initial hits · engine first token | 22.934 | 22.822 | -0.5% |
| Five initial hits · worker wait | 18.935 | 18.844 | -0.5% |
| Five continuations · client first usable | 34.880 | 26.745 | -23.3% |
| Five continuations · engine first token | 27.133 | 20.616 | -24.0% |
| Five continuations · worker wait | 12.679 | 9.318 | -26.5% |
| Five continuations · all finished | 70.725 | 48.479 | -31.5% |
| Both waves · average net wait | 26.671 | 24.328 | -8.8% |
| Both waves · output tokens/s | 9.490 | 10.961 | 15.5% |
| Both waves · steps/min | 4.659 | 5.381 | 15.5% |
| Including five seeds · steps/min | 2.894 | 3.168 | 9.5% |
| Computed prompt positions | 46,096 | 38,928 | -15.6% |
| Slowest client first usable | 96.211 | 99.751 | 3.7% |

## Per-resident medians

Seconds from submission. Each arrow reads v27b to v28c.

| Wave | Agent | Prompt | Reused | Engine first | Client first | Worker wait | Complete |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | I | 3548 | 2560 → 2560 | 10.950 → 10.548 | 22.352 → 21.860 | 8.066 → 7.696 | 22.353 → 21.925 |
| 1 | D | 9920 | 8704 → 8704 | 16.859 → 16.555 | 29.990 → 29.369 | 12.974 → 12.716 | 30.064 → 29.446 |
| 1 | G | 10488 | 9216 → 9216 | 22.934 → 22.822 | 37.585 → 37.044 | 18.935 → 18.844 | 37.671 → 37.115 |
| 1 | B | 2950 | 0 → 0 | 8.340 → 8.291 | 8.470 → 8.417 | 0.000 → 0.000 | 41.850 → 41.112 |
| 1 | H | 9906 | 7680 → 7680 | 45.472 → 45.227 | 61.412 → 60.757 | 38.612 → 38.383 | 61.413 → 60.759 |
| 1 | E | 2949 | 0 → 0 | 35.913 → 35.256 | 43.928 → 43.180 | 27.628 → 27.005 | 66.450 → 65.580 |
| 1 | A | 10484 | 7680 → 7680 | 57.215 → 56.831 | 71.148 → 71.258 | 48.560 → 48.244 | 71.150 → 71.260 |
| 1 | C | 8083 | 0 → 0 | 83.864 → 87.466 | 96.211 → 99.751 | 60.666 → 60.009 | 96.211 → 99.751 |
| 1 | F | 2903 | 0 → 0 | 79.782 → 78.070 | 80.073 → 78.353 | 71.589 → 75.531 | 86.526 → 84.756 |
| 2 | I | 3782 | 2560 → 3072 | 3.761 → 2.276 | 5.079 → 3.593 | 0.075 → 0.052 | 7.174 → 4.196 |
| 2 | G | 12248 | 9216 → 10240 | 12.464 → 9.108 | 20.961 → 15.968 | 3.230 → 2.998 | 20.965 → 15.970 |
| 2 | D | 13528 | 8704 → 9728 | 27.133 → 20.616 | 34.880 → 26.745 | 12.679 → 9.318 | 34.883 → 26.748 |
| 2 | H | 13284 | 7680 → 9728 | 42.783 → 41.128 | 52.349 → 47.263 | 25.630 → 30.190 | 52.351 → 47.265 |
| 2 | A | 13703 | 7680 → 10240 | 62.777 → 30.178 | 69.808 → 37.062 | 44.719 → 19.944 | 69.809 → 37.065 |

## Trial wall times

Seconds per trial. The seeded total is measured from the first seed admission to completion of the last engine step. It excludes model startup.

| Run | Nine requests | Five continuations | Timed | With seeding | Extra paired rows |
|---|---:|---:|---:|---:|---:|
| ctrl28a | 109.703 | 70.016 | 179.719 | 289.639 | 0 |
| ctrl28f | 109.910 | 70.755 | 180.665 | 290.631 | 0 |
| ctrl28g | 109.802 | 70.725 | 180.527 | 290.401 | 0 |
| new28c1 | 107.542 | 48.444 | 155.986 | 265.000 | 2048 |
| new28c2 | 107.743 | 48.479 | 156.222 | 265.376 | 2048 |
| new28c3 | 107.513 | 48.576 | 156.089 | 265.010 | 2048 |

## Live research after resuming dispatch

All nine resident processes resumed. The leader admitted eight concurrent requests and the first completed gateway response was HTTP 200 after 943.390 seconds. The corresponding worker window had one completion. Its 34,600 input positions had zero restored positions. The leader reported 512 paired rows, 114.394 seconds of owned prefill work, 810.654 seconds waiting, 925.048 seconds to first token and 939.625 seconds to finish 267 tokens. These timings are a separate observation outside the controlled trial. The gateway logged zero local wait. The worker accounted for 87.6% of first-token time as waiting.

The longest scored prompt was 13,703 positions. A cold request beyond the 16,384-position direct span competes for multiple turns, and a later block using the sparse shortlist cannot take the paired direct path. The next measurement should compare simultaneous long cold arrivals with long incremental continuations, including time to the first completed action and the slowest lane. Separate missing handles from changed transcripts before attributing cold starts to the scheduler. No production speedup estimate follows from a single live completion.

## What changed

The [previous scheduler](DEEPSEEK_1214_TURNS.md) advanced a short request on a verified hit. It only published snapshots on cold requests. The next use of a hit with `cache_prompt=true` still started from the original boundary. The old pairing rule also excluded compact lanes even though they already held their own KV planes.

* The two TP ranks still process two independent 512-row streams in one 1,024-row projection graph. Each stream has its own positions, Engram history, attention, recurrent state and address space. No prefix crosses residents. When the waiting lane is zero, the compact owner takes the second physical half and the waiting lane takes the first. Only the latter can use the wide mapping. The owner keeps its turn and both clients keep their row counters. Compact followers keep the finished block on their own device planes. Only a paged follower exports a block to its private tail. A new compact lane clears stale peer history at position zero.
* The first owner and verified short hits keep their ordinary paths. A cold owner cannot borrow another block while a short hit is pending. When a queued owner can finish within the direct attention span, it uses measured elapsed time and the number of processed positions to budget further pairs. Longer owners can lend at most one more block than they received. Both positions are bounded by direct attention. The last full block, checkpoint and partial tail stay with their owner. There is no timer waiting for a batch.
* For tool calls, send the last private `prompt_cache_key` with the entire new transcript and `cache_prompt=true`. The worker verifies the original prefix, including image data. At the last full 512-row boundary before the final replay token, an exclusive holder may extend the saved volume. Both ranks append exactly the new aligned pages from the restored device view, refresh the per-lane rings and update ownership. A switched-out lane may already have spilled part of that delta into a temporary volume. Only the range after the previous split is published. No volume chain grows with conversation depth.
* The leader rotates the capability in the same directory slot under the step lock. The reply only exposes it after the two-rank seal. Keep the last key if usage omits a replacement. A second active reader, expiration, eviction or lack of a new full block prevents promotion. A stale or mismatched handle gives a cold request. If the response is lost after the seal, the caller may pay for a cold replay. Cache handles remain volatile and private to one model instance.

## Reproduction

Use the [MoonBit replay client](../benchmarks/gpu_pipeline/resident_replay.mbtx) on the TP leader with the original [nine-resident contract](DEEPSEEK_1214_TURNS.md#workload). The private input extends the previous corpus with an optional `follow` request containing each resident's next recorded assistant and complete tool-result messages. Replay the fixed transcript even when the live continuation would have chosen a different tool. Do not re-execute tools, write to MoonBook or send notifications.

1. Start the same two GB10s, peer then leader. Keep EXL3 weights, TP2 RoCE, eight lanes, v26 CUDA image, LunaCake NVMe, paired prefill, speculative decoding and sampling unchanged. Stop new resident dispatch and exclude other callers. Use the same client on both versions, an owner-only directory, and the existing worker environment. Launch with the private directory and a comma-separated list of fresh run labels.
2. Before **each** trial, issue five independent one-token seeds for I, D, G, A and H. Exclude seeding and process load from the two timed waves. Check all five starting hit lengths. The first wave requests publication on those five hits. B, C, E and F are cold. Submit B C E I D G A H 300 ms apart and submit F on first completion. No ninth-slot retries. Wait for all nine to complete.
3. In the second wave, submit I D G A H with their frozen additional evidence 300 ms apart, using the most recently returned handle. Receive the entire stream up to the terminal marker. Output limit 1,024. Compare the exact text, ordered tool functions and arguments, termination reason and token counts. Exclude ephemeral request IDs, tool IDs and handles.
4. The measurements cover model work through the leader's private HTTP endpoint. They exclude the public gateway queue, external tools and time to an independently verified market result. A completed step can be the choice of a next action. Identical answers on this workload establish replay parity, with no claim about predictive accuracy.

## Measurement definitions

Client first usable output starts at submission and ends at the first nonempty text or tool delta. Tool arguments must finish before dispatch. Engine first token starts inside generation and includes worker wait plus owned work. Worker wait follows v27b and includes contention, yields, cache setup and time a follower is advanced by another lane. The additional `shared_ms` field lets us subtract that last interval when reporting net wait. Sum the two wave wall times from first submission to all streams closed, including F's deferred admission. Divide completed model steps or actual generated tokens by that elapsed time. Pooled rates use all trials. The paired medians take the within-trial median first, then the median of the three trials.

## Validation and deployment

- The [v27b baseline](DEEPSEEK_1214_TURNS.md) is commit `b8643e192`. Both ranks were restarted in an idle window with the measured v28c worker. The first stage was ready 184 seconds after leader start on v27b and 181 seconds on each candidate. There was one startup observation per version. Both ranks reported zero automatic restarts at qualification. Compare the running binaries, image and mapped provider with the digests in the timing record. Revert both worker paths to v27b together to roll back. Restart the peer before the leader. Existing handles will be cold.
- Trial order was three retained controls, one intermediate and three final trials. The v27b sequence also included an overlapping public request during ctrl28b, a stopped seed phase on ctrl28c and an HTTP 503 on ctrl28d while the worker served external traffic. All three are excluded. The public route stayed configured. Wait for idle before retrying. Each included trial has exactly 19 admissions and completions with the expected lengths, including five seeds. These were sequential deployments on the same pair, so host timing drift remains possible.
- v28b took 111.181 and 50.245 seconds. The second wave used 43,008 cached positions, up from 35,840. The first wave packed zero rows because F reused slot zero and that slot cannot run in the second half of the graph. Reversing the physical layout in v28c enabled four paired passes in every scored run. The row totals supplied by C and received by F match. This intermediate result is diagnostic only.
- All 42 matched outputs were identical, including 33 tool-call responses and nine text responses. Every timed trial generated 1,711 tokens. The independent [fork probe](../benchmarks/gpu_pipeline/resident_lease_probe.mbtx) uses the same private runtime environment on an idle leader. Both readers hit 512 positions. One published the extension. The next continuation reused 1,536 positions. A retired key and divergent text both missed, and the restored and cold messages matched.
- Native check and both MoonBit replay checks passed with warnings denied. The 41 focused tests passed. The full suite passed 5,715 of 5,725 tests. The ten failing GLM transport and packed-execution cases matched the control diagnostics. OCI packaging passed. Broad boundary and CUDA ABI checks remain red on the control, including stale source checks, PCRE2 availability and three oversized CUDA C files. Moving HTTP admission out of chat removed that file's length finding. There are no CUDA or native ABI changes here.
