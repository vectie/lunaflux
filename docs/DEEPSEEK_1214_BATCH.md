# DeepSeek 1214 TP2 cold prefill

## Measurement contract

Compare the elapsed time until **all eight** responses finish on two GB10 Sparks with TP2 over RoCE. Use the [same clients and messages](DEEPSEEK_1214_PAGING.md#reproducing-the-v24-probes) as the [v25b experiment](DEEPSEEK_1214_PREFILL.md). Eight simultaneous SSE POSTs start with different instructions. Each asks for 40 ordered integers. Eight inputs total 71,204 positions. Each reserves 16,384 output tokens and accepts 79. Temperature is zero. All eight ask to save a checkpoint, without submitting any handle. Require zero cached positions. No change to the tokenizer, six-expert selection, EXL3 weights, attention key selection, TP reduction precision, draft policy or LunaCake provider.

Cold refers to the prompts. Weights are loaded before the timer begins. Each batch uses unbuffered curl on the leader. Measure the first nonempty content delta relative to the shared launch time. Measure the slowest transfer with curl time_total. Count 632 generated tokens once. A one-token probe, a server heartbeat, and a 16K output reservation are not evidence of 16K generation. No maximum-length test was run.

The control was the live v25b instance. Trials were grouped by build to avoid repeated production reloads. Each replacement ran a four-request smoke test before the long cold pair. Graph capture for previously unseen layouts is included. Hardware probes, sanitizer and serving timings ran separately. These short runs show repeatability on this input distribution. They do not establish speedups for arbitrary text or a service-level percentile.

## Kernel qualification

The TP2 prefill plan routes at least 128 rows to a two-head attention kernel. Both heads have identical key indices, so a warp fetches KV data once for the pair and applies separate queries and weights. Each rank owns 32 heads and launches 16 paired CTAs per row. A preliminary 32-CTA launch wrote into the other half of a canary-filled buffer and was rejected before deployment. Keep both rank offsets in the differential test.

Direct index stripes evaluate four keys per warp while preserving the dot-product order. The two-stage shortlist and partial stripes keep the original scorer. For wide dense and routed EXL3 projections, one warp completes a 128-channel Hadamard row. It performs the same five XOR stages on each 32-channel quarter, then combines those quarters in registers. Small decode kernels are unchanged.

Use [the CUDA driver probe](../benchmarks/gpu_pipeline/deepseek_prefill_pair.cu) with the original and candidate AOT images. The probe alternates order, times CUDA events, and compares complete output buffers at warmup and at the end, including inactive words. The generated data are synthetic. The MoE fixture exercises different job sizes with reused weights and does not model the exact checkpoint's working set. Admin-only performance counters were not collected. The kernel measurements show elapsed cost, not measured DRAM bandwidth.

| Operation | Old ms | New ms |
|---|---:|---:|
| Attention, 512 rows at position 0 | 4.6151 | 2.8109 |
| Attention, rank 1 at position 512 | 8.5402 | 4.7534 |
| Attention, ratio 2 at position 4096 | 8.6528 | 4.8946 |
| Attention, ratio 1 at position 8192 | 8.5740 | 4.8579 |
| Index score, 32 rows at position 8192 | 1.5121 | 0.9858 |
| Key selection, same stripe | 0.0473 | 0.0470 |
| TP dense projection HB10 | 0.7309 | 0.6766 |
| Routed Gate/Up HB6 | 1.9873 | 1.9617 |
| Routed Down HB6 | 1.0237 | 0.9705 |

Nine measured repetitions per image on the peer, outside production traffic. Compute Sanitizer memcheck with leak checking reported zero errors and zero leaked allocations on the probe. The generic AKO BF16-error runner does not consume the driver's byte comparisons. Use the driver directly.

```sh
moon build --target native --release cmd/deepseek_service
_build/native/release/build/cmd/deepseek_service/deepseek_service.exe export service.cu
nvcc -O3 -std=c++17 --cubin -arch=sm_121a service.cu -o service-v26.cubin
g++ -x c++ -O2 -I/usr/local/cuda/include benchmarks/gpu_pipeline/deepseek_prefill_pair.cu -lcuda -o pair-probe
./pair-probe service-v21.cubin service-v26.cubin 9
compute-sanitizer --tool memcheck --leak-check full --error-exitcode 53 ./pair-probe service-v21.cubin service-v26.cubin 1
```

## Two requests per projection batch

LFV4 checks the pair setting at startup. Enable `LUNAFLUX_PREFILL_PAIR=1` on both TP ranks to allow two 512-row blocks from independent cold paged text requests to occupy one 1,024-row graph. The current turn can take a block from an already waiting request. It never waits to form a pair. Slot zero cannot serve as the second member because its cache aliases the shared full-width arena. Positions and histories can differ. Both ends must remain inside the 16,384-key direct range.

- The two input streams have independent token positions and Engram histories. Dense projections, router and grouped expert jobs see one taller matrix. The query index uses the correct key allocation for each 32-row stripe. Attention, pooling, key normalization, window and draft state use separate per-slot views. Exact FP32 TP sums still use two sets of the normal 512-row stripes.
- The second stream appends aligned compact pages to its own LunaCake volume. Its owner resumes at the actual advanced cursor, seals its own prefix and finishes its own partial block. The first stream owns the active wide slot. Cache hits and visual requests use the single-request path. An HTTP cancellation unregisters the offer and the step lock protects device state through the exchange.
- Each graph identity includes both slots, row count, direct/refinement mode and layout. The larger projection scratch is conditional. Keep the two TP ranks in lockstep on protocol, image and enablement. A service restart invalidates the previous private handles.

Use the workload replay and per-request timing vectors in [the measured results](DEEPSEEK_1214_BATCH.json). The number of borrowed rows must equal the number paired. Work time for a combined pass is charged to the owner running the pass. For a waiting client, some work may already have happened during its wait. Do not sum the two clients' wall-clock times to infer GPU time.

## Turn policy

v26a used just the new device code. v26c added aggressive cross-request packing. The first request used 13 passes to compute 6,656 positions for the next one. After hitting the existing 30-second time slice it rejoined at the back of the queue. That first arrival waited about 174 seconds for text. The second arrival returned first. The latency inversion repeated in both trials. In each case the count of rows supplied and received balanced exactly.

v26d leaves an uncontended turn to its owner. A queued request can give the next request the work it has already received plus one new full chunk. This bounds the extra work charged to any one owner. After a measured step the scheduler projects the remaining cost from elapsed turn time and total processed rows, counting both halves of packed steps. It stops offering additional capacity if the estimate would exceed the current time slice. Estimates do not replace the existing wall-clock and row limits. The TP image and sampling settings are unchanged from v26c.

## Measurements

Two runs per worker. Times in each summary column are the arithmetic means of the corresponding per-run statistics.

| Build | Earliest text s | Median text s | Last text s | All done s | Gross output tok/s |
|---|---:|---:|---:|---:|---:|
| v25b | 24.59 | 114.35 | 204.66 | 205.72 | 3.07 |
| v26a | 21.64 | 100.88 | 180.75 | 181.82 | 3.48 |
| v26c | 41.10 | 143.68 | 177.61 | 178.74 | 3.54 |
| v26d | 21.62 | 104.02 | 178.75 | 179.80 | 3.52 |

| Run | Earliest text s | Median text s | Last text s | All done s | Gross output tok/s | Paired passes |
|---|---:|---:|---:|---:|---:|---:|
| base26a | 24.53 | 114.36 | 204.81 | 205.88 | 3.07 | 0 |
| base26b | 24.64 | 114.33 | 204.52 | 205.57 | 3.07 | 0 |
| fused26a | 21.68 | 100.98 | 181.16 | 182.24 | 3.47 | 0 |
| fused26b | 21.60 | 100.78 | 180.35 | 181.40 | 3.48 | 0 |
| pair26a | 40.99 | 143.57 | 177.61 | 178.78 | 3.54 | 63 |
| pair26b | 41.21 | 143.79 | 177.60 | 178.69 | 3.54 | 63 |
| fair26a | 21.59 | 103.96 | 178.66 | 179.73 | 3.52 | 21 |
| fair26b | 21.64 | 104.09 | 178.84 | 179.86 | 3.51 | 21 |

The final policy saves 25.93 seconds (12.6%) on average compared with v25b. The device changes alone save 23.90 seconds. The incremental difference between v26a and v26d is 2.02 seconds in these two trials. That smaller difference needs more trials across varied prompt lengths to generalize. The greedy policy wins on the last completion but first text arrives late and two requests wait nearly until the end.

While other clients are prefilling, a longer GPU pass can delay the next verifier step. In the overlapping cold burst, median per-stream decode rate changed from 32.83 to 23.14 tok/s. That includes pauses for other requests. The scheduler changed how GPU time is divided. The device probe does not measure standalone decode throughput. The gross rate above includes the entire prefill and counts only final output tokens.

## How to roll out

1. Drain both peers. Keep the previous matching worker, AOT image, LunaCake and configuration available together. Deploy the same protocol and settings on both peers. Start the peer before the leader.
2. Run the full configured stripe and two FP32 reductions in the startup probe. On v26b the probe read the expanded activation region after writing only half. It failed before serving. v26c sizes both sides of the comparison to the configured stripe and handles the absence of a follower during the probe.
3. Check both ranks, then verify the model endpoint, mixed histories, eight uncached streams and eight independent cache hits. Include a prompt crossing 16,384 positions to reach the refinement path.
4. To keep the kernel changes without packing, omit `LUNAFLUX_PREFILL_PAIR` on **both** peers and reload. This is the source default. For a full rollback restore both matching workers and their AOT image. After any restart request a new cache handle.

## Regression scope

`moon info`, `moon fmt` and the native warning-denied check completed on the build host. All 34 focused tests passed in the service, tiered store, prefix lease, sequence slots and pager packages. The full native suite passed 5,708 of 5,718. The same ten GLM expert transport and packed execution cases failed on the control. These are tracked separately from the DeepSeek output checks.

All 64 cold responses passed the ordered-integer replay, finish reason and usage checks. All eight runs used 129 verifier steps, with 503 of 593 proposed tokens accepted. Both v26d runs used 21 packed passes, covering 21,504 of 71,204 input positions per run. We retained v26d on both ranks to avoid v26c's queue inversion. v26a has the best median first text and smoother per-stream decode in this comparison.

The final independent prefix replay reused 8,704 positions on every request and returned all eight correct streams in 16.35 seconds (median text 3.64 seconds). The separate eight short prompts finished in 8.78 seconds. Eight non-streaming outputs matched the serial reference including finish reason and token counts. All 12 [objective answers](DEEPSEEK_1214_TP2.json) matched the control exactly. Four mixed-history requests recovered distinct numeric codes and the correct country. The 16,646- and 1,136-token requests also retrieved the correct codes on opposite sides of the direct-key threshold. These checks do not establish general accuracy parity on unseen workloads.
