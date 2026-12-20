# DeepSeek V4.1 Flash 1214 on two Sparks, opt12

2026-12-21 · [Measurements and prompts](DEEPSEEK_1214_OPT12.json) · [Previous TP2 study](DEEPSEEK_1214_TP2.md)

## Deployment result

The original sliding-window failure was reproduced and fixed on this workload. With production capacity the mixed decode median moved from 65.33 to **58.98 ms/step**, 48.73 to **51.98 visible tokens/s**, and 30.30 to **32.42 end-to-end tokens/s**. The old service pruned experts. With all six experts on both versions the improvement was 76.62 to 58.98 ms/step. Neither comparison meets the 40 ms target.

The 32K side-by-side comparison isolates most of the remaining difference to first-token latency and mean step cost. The final weight-read change alone saved 0.73 ms/step on this workload. The isolated projection speedups below cannot be added to estimate whole-step savings. Next, time the two ranks' reduction entry/exit and grouped projections on the same prompts, separately from throughput runs. The 32-row prompt limit also leaves a large gap on long inputs. Compare larger resident prompt tiles before changing draft policy again.

## Reproducing the broken code

The previous deployment ran `03f5136e` with expert top-p 0.70. It passed all 12 short questions but produced `for i, num Kenny in enumerate(nums):` on the sliding-window task. At full routing the old implementation still produced `for i, val Montes := enumerate(nums):`. Raising the output limit to 768 exposed the full code block. Disabling the cutoff alone did not repair the Python.

The diagnostic builds compared greedy token IDs on both ranks. For each inspected prefix the audit re-ran the target with a single row and with a speculative suffix, then followed the single-row decision. The serial and normal streams were checked separately. No user prompt or generated token is special-cased in the runtime.

| Diagnostic build, all six target experts | Unequal next IDs on shared histories | Independent generation |
|---|---:|---|
| opt11 | 2 / 209 | Diverged after input position 155, zero-based |
| Same arithmetic for target widths 1–6 | 0 / 259 | Same first 302 output IDs, still invalid Python |
| Plus backbone metadata, FP32 routing and HC reduction changes | 0 / 269 | Same first 280 output IDs, valid Python |

At position 155, serial produced ID 19903, the normal multi-row run produced 124042 and the audit with a different suffix produced 295. The second audit disagreement was at 168. These are argmax tests over sampled histories, not proof of bit-identical logits for all inputs.

* The single-row TP path now shares tensor-core FP16 inputs, FP32 accumulators, split-K merges, grouped experts, vocabulary and mix calculations with multi-row verification. Target routing keeps FP32 logits through biased selection and all six selected experts. `LUNAFLUX_SPECULATIVE=0` selects serial decoding for comparison.
* The 43 compression ratios comprise two local layers, 18 with ratio two, 20 with ratio one and three local draft layers. The old boundary at 37 disabled compressed keys and the corresponding positional transform on backbone layers 37–39. DSpark reading those hidden states does not make them draft layers. Only 40–42 belong to the draft model. The metadata fix was measured together with the routing and HC changes, so the experiment does not assign the syntax repair to any one of those three.
* The 32-row prompt graph needs 16 paired carry slots. Prompt tails use legal 8-row blocks, then 1–6 rows. A seven-row tail runs as six plus one. Tests cover end positions, ring separation and rejections.

## What the reference does differently

TensorFold base `83b5b7f1` with the 1214 recipe `0e04751f` was read and run as an independent control. In the staged source see `zig/src/families/deepseek_v41/{block_attn,block_moe,dspark_slots}.zig` and `zig/kernels/cuda/{exl3_decode,exl3_grouped}.cuh`.

* TensorFold groups expert members before projecting and uses width-dependent tile plans. Its prefill uses segmented replay and FP8 dense projections. LunaFlux keeps EXL3 weights and uses groups of eight for dense prompt projections, including the output projection. The full prompt is split into chunks of at most 32 rows. A 1,198-token prompt still requires 37 full chunks plus 8 and 6 rows.
* For LunaFlux a warp now extracts overlapping circular windows directly into half2 MMA fragments. An independent scalar bit reader matched all 5,242,880 decoded values across widths 5, 6, 8, 10 and 12 (half bits). Compute Sanitizer checked this helper for memory errors, leaks, races, initialization and synchronization on the build host. This is a component test. The full server was tested on GB10.
* TP2 can reduce six FP32 rows of width 5,120 in one 128 KiB stripe. A rank no longer has to wait for another transaction after row four. Keep the smaller stripe for the larger exchange.
* A six-row step can require 144 small Engram reads per rank. Queue advisory reads for the batch on the pinned descriptors before exact reads, retaining errors and file ownership. Eight isolated cold-read trials changed the median from 31.03 to 0.64 ms on rank 0 and 46.85 to 0.83 ms on rank 1. These are I/O experiments, not per-step savings.

### Why 40 ms remains difficult

In a separate pre-optimization trace of the corrected target on rank 0, 44 six-row verifications and 41 draft graphs showed about 81 ms of target work per step. Routed Gate/Up accounted for about 21.8 ms and Down for 10.3 ms. Dense split projection took about 10 ms and attention about 7.3 ms. The median host gap after the draft was 27.3 ms. Reduction times include waiting for the other rank. This trace predates the I/O and scheduling changes and is excluded from all formal timings.

The same 624-token response took 23.936 s in the diagnostic build and 17.469 s in the fixed-width production-capacity build. Both used 209 steps. Cache state and several code changes varied together. The I/O change alone cannot account for the remaining GPU gap.

## Scheduling and prefill

TensorFold's `SlotPass.recordConf` multiplies draft confidence along the prefix. `noteVerify` uses the result to switch the next slot between narrow and wide programs. In LunaFlux each rank computes the local softmax mass relative to its own maximum. The two maxima, IDs and masses travel in the existing 16-byte top-token exchange. Rescale both masses to the winning maximum before taking the reciprocal. This avoids overestimating confidence when the other vocabulary shard also contains plausible tokens.

For depth d, expected progress is one plus the sum of cumulative acceptance probabilities through d. Choose the depth with maximum expected progress per estimated millisecond. The fixed GB10 cost approximation uses 39 ms for one row and 42 ms more for five additional rows. It only chooses the verification width. It never changes sampling, routed experts, accepted IDs or stop rules. The five draft logits are still produced, and a low-confidence suffix can be skipped by the verifier.

The fixed-width and adaptive runs at production capacity had identical text across all 49 requests. On the eight mixed requests, proposals fell from 285 to 191, accepted proposals went from 136 to 133, and target calls went from 58 to 61. The new schedule paid for three extra calls but processed 94 fewer candidate rows. The median dropped from 71.05 to 60.41 ms per call. On the programming request, 1,041 proposed positions became 672 and wall time dropped from 17.469 to 15.331 s with the same 624 output tokens.

The final grouping pass uses one 256-thread block for the whole stripe. A bit for each row records which of 384 experts was chosen. Per-warp ballots assign deterministic jobs in input order. Each job packs at most eight members, retaining the original row and route slot for both projections. This shares weights even when rows using the same expert land in different groups of eight. It also handles empty draft slots and a single expert appearing in every row.

## Isolated expert projections

The reference `zig/kernels/cuda/exl3_block/x3ld.cu` uses vectors of packed words, a register ring and a warp-local shared-memory tile. It issues loads ahead of arithmetic. LunaFlux previously issued overlapping per-lane reads in `dot_mma_grouped`. The new code loads aligned 16-byte vectors once per warp and exposes two adjacent packets through a shared tile. It keeps the original split boundaries, lane mapping and FP32 summation order.

For the choice of prefetch depth, the two boards ran four alternatives on synthetic packed 3-bit weights in separate CUDA contexts outside the streaming test. Measurements are median microseconds over eight interleaved batches of 28 launches. Each alternative had to produce the same output bytes as direct reads. These are single-projection measurements with no communication. The table reports three rows / 16 experts and six rows / 30 experts.

| Rank | Rows | Projection | Direct | Register lookahead | Shared, depth 1 | Shared, depth 2 |
|---|---:|---|---:|---:|---:|---:|
| 0 | 3 | Gate/Up | 405.57 | 358.14 | 338.55 | 342.25 |
| 0 | 3 | Down | 203.02 | 183.25 | 177.27 | 163.36 |
| 0 | 6 | Gate/Up | 778.26 | 688.95 | 645.59 | 643.81 |
| 0 | 6 | Down | 378.73 | 345.20 | 317.67 | 308.78 |
| 1 | 3 | Gate/Up | 401.85 | 352.03 | 342.73 | 350.50 |
| 1 | 3 | Down | 208.08 | 186.78 | 180.75 | 169.84 |
| 1 | 6 | Gate/Up | 775.29 | 660.46 | 614.91 | 626.05 |
| 1 | 6 | Down | 384.64 | 347.29 | 324.47 | 306.86 |

The split Gate/Up path uses depth one and Down uses two. Both non-split prompt projections use two. A second check against the actual compiled opt12f module gave 623.08 / 625.72 µs Gate/Up and 313.22 / 303.50 µs Down at six rows on ranks 0 / 1 respectively.

Separate byte checks compared opt12e and opt12f images on both GPUs for 3- and 6-row verification at 2.5, 3 and 4 bits and 8- and 32-row prefill at 2.5 and 3 bits. Synthetic prompt cases used a zero rank offset. The first temporary harness sized Down like Gate/Up, which is too small for 32 rows. It failed in the comparison process. Rerunning with the service's actual Down stride of 71,680 bytes per row passed. There is no universal speedup on every shape, especially 2.5-bit prompt Gate/Up. Use the real mixed sweep for the deployment decision.

## Matched protocol

Two DGX Sparks (.178 and .179), TP2 on the same RoCE rail, same local DeepSeek-V4.1-Flash-1214 EXL3 weights, tokenizer, Engram tables, messages, order and budgets. Each server handled one streaming request at a time with temperature zero and thinking off. The control reported zero cached prompt tokens. Both used copy proposals and DSpark, with up to five proposed tokens. The engines choose their own kernels and widths. TensorFold used its own private endpoint, reached through an SSH forward from the same client host. Measure the response stream at the client. No profiler ran during timed requests.

Run the eight mixed requests once to warm up, then three times for measurement. Follow with the 12 short cases, three 196-token continuation requests, a 1,198-token retrieval and the 768-token-budget programming case. The [JSON](DEEPSEEK_1214_OPT12.json) includes the prompts, limits, per-pass counters and timings. The old pruned record comes from the earlier same-day run. Compare the new full-routing runs against the repeated unpruned opt11 control as well.

* Count visible output by re-encoding the text, excluding EOS and discarded proposals. For each sweep divide the sum of visible tokens after each first token by the sum of decode seconds. Step time uses the same seconds divided by server-reported target steps. It includes draft work, verification, host gaps and streaming overhead. It is not a CUDA event time.
* Short answers use trimmed, case-insensitive exact comparison. Check the retrieval value separately. Check syntax on the first Python block. For reviewed functions only, compare sliding-window outputs against brute force for all length 1–7 arrays over `{-1,0,1}` and every legal window. Independently evaluate the two generated assertions. The 21,324 inputs test one generated function, not 21,324 independent coding prompts.
* TensorFold could not reserve 540,672 positions on this pair with its 2 GiB floor (about 1.40 GiB free). Both capacity-matched runs use a 32,768-position pool. The LunaFlux bench build limits input to 16,384 and output to 16,384 and retains production-sized score scratch. The exported CUDA is byte-identical to its full-capacity counterpart. Production limits stay at 524,288 input and 16,384 output. The largest timed prompt here was 1,198 tokens.

## Measured performance

Times under Step, Decode and End to end are medians of three eight-request sweeps. The last two columns are individual requests from the same 49-request sequence. They measure start latency and completion time respectively. The two opt11 code outputs fail syntax checks.

| Engine | KV pool | Step ms | Decode tok/s | End to end tok/s | Retrieval first s | Code wall s |
|---|---:|---:|---:|---:|---:|---:|
| opt11, top-p .70, previous service | 540,672 | 65.33 | 48.73 | 30.30 | 10.594 | 16.240 |
| opt11, all six | 540,672 | 76.62 | 44.75 | 26.92 | 12.796 | 25.707 |
| opt12c, full target, fixed verification | 540,672 | 71.05 | 45.38 | 29.40 | 10.789 | 17.469 |
| opt12d, adaptive verification | 540,672 | 60.41 | 50.75 | 31.44 | 10.791 | 15.331 |
| opt12e, adaptive and grouped | 540,672 | 59.42 | 51.59 | 32.17 | 8.453 | 15.358 |
| opt12f, staged weight reads | 540,672 | 58.98 | 51.98 | 32.42 | 8.291 | 14.855 |
| opt12c, fixed verification | 32,768 | 71.00 | 45.41 | 29.34 | 10.789 | 17.418 |
| opt12e, adaptive and grouped | 32,768 | 59.40 | 51.61 | 32.13 | 8.440 | 15.343 |
| opt12f, staged weight reads | 32,768 | 58.67 | 52.25 | 32.60 | 8.318 | 14.932 |
| TensorFold, full target | 32,768 | 40.50 | 79.60 | 53.01 | 0.611 | 8.680 |

**The 40 ms goal remains open.** At matched capacity both engines generated the same text for the entire mixed suite, including the 64-token-capped counting prompt. The longer 196-token continuation is also length-limited. These measure throughput and do not count toward the 12 short answers. Of 49 responses, only the final program differed between the new engine and TensorFold. Both implementations passed the 21,324 independent inputs. LunaFlux passed both of its own assertions. TensorFold passed one of its two.

Across eight matched prompts, mean total time differed by 2.278 s. First token latency contributed 1.057 s. Decode took 3.572 s over 61 steps versus 2.352 s over 58. At TensorFold’s mean cost, three additional steps contribute 0.122 s and higher mean cost contributes 1.099 s. This accounting does not attribute engine differences to individual GPU kernels. At 61 calls per sweep, matching the reference decode interval would require 38.55 ms per step.

At the original 384-token limit, all three opt11 attempts failed at line 18. On opt12f all three code blocks parsed and matched the complete 768-budget implementation. The explanation still hit the configured length limit. Three production-capacity runs returned identical 624-token programming answers in 14.855, 14.477, 14.501 s. The first code fence closed by token 334. Three retrieval requests returned 6724 with first-token times of 8.291, 8.268, 8.276 s. Two additional generated functions passed all four of their assertions. The lower-bound implementation matched the standard insertion point on 5,544 cases and two-sum matched an exhaustive oracle on 22,960 cases. These small-array checks included empty inputs, duplicates and absent targets.

## Verification and replay

On the Linux build host, the warning-denied native check passed. The 31 focused service and filesystem tests passed. The ordered-executor, NCCL and approved-filesystem sanitizer checks and the approved-filesystem ABI check passed. For an independent CUDA replay use the built host service executable and a test GPU with the corresponding target.

```sh
moon build --target native --release cmd/deepseek_service
scripts/probe-deepseek-1214-cuda.sh \
  _build/native/release/build/cmd/deepseek_service/deepseek_service.exe sm_75
```

The full native suite reported 5,686 of 5,696 passing. All ten failures were also present on the pre-change baseline (5,683 of 5,693). The sorted GLM failure lines under `tests/packed_moe_execution` had the same digest on both runs. No expected outputs were refreshed. Optional unrelated media checks without their fixtures were skipped. The accuracy evidence here covers the stated prompts and functions only.

To roll back, restore the saved opt11 unit and its matching executable and CUDA digest on **both** ranks. Do not mix versions. The opt11 deployment also restores its original expert cutoff and known syntax defect.
