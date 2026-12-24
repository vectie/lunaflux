# DeepSeek 1214 · why a decode step costs more · 2026-12-24

The user-visible quantity is tokens after the first text divided by elapsed decode time. Split that into **progress per target call** and **cost per call**. Verify both. A higher draft acceptance percentage alone can come from trying fewer guesses. Count verified steps and delivered tokens as well. Prefill, queueing and tool execution are separate costs.

- [Previous production run](DEEPSEEK_1214_DECODE_20261224.md), [historical TensorFold run](DEEPSEEK_1214_OPT12.json) under `tf-opt12-full`, [paired measurements and release results](DEEPSEEK_1214_TENSORFOLD_DECODE_20261224.json).
- Both use two GB10s, 1214, full routing, single sequence, greedy text. The archived TensorFold control had a **32,768** pool. LunaFlux kept the production **524,288** context, eight lanes and prefix storage. TensorFold counts visible re-tokenized output. LunaFlux's service counter can differ. These are historical comparisons with different capacity and timing boundaries. Only the two LunaFlux releases were measured on this production path in this series.
- The best control is the 196-token repeat. Both systems accepted 162/162 in 33 steps. No better speculation ratio can account for the timing gap in that case. Coding answers have different lengths and different draft decisions.

## Source review and transfer

Inspected the staged [TensorFold base](https://github.com/ashhart/TensorFold/tree/83b5b7f186570f74066f31454b43f499d54a8628) with [1214 recipe](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/tree/0e04751f7cb69b62b1b5397820b3b281bea642be) identified by [the TP2 record](DEEPSEEK_1214_TP2.md). The staged source has no independent Git metadata. The control executable on disk matched the archived SHA-256 `a3dde1a13a1956b58f58f252bebf962e07be6afce61a3e41949493c935362b02`. Line references below are to this source tree under `zig/`. Its configuration template enables R1, X3LD_EPI, future prefetch and draft overlap. Its pool setting differs from the archived run. A switch present in that template cannot prove which kernels executed in the archived run.

| Area | TensorFold source and mechanism | LunaFlux difference and decision |
|---|---|---|
| Narrow MoE | `src/families/deepseek_v41/block_moe.zig:174–347` groups routed and shared work. `kernels/cuda/exl3_block/x3ld.cu:42–161` pipelines weights and activation loads before MMA. `common/cp_async.cuh:68–94,126` gives these streams different cache priorities. | Reuse a small activation across many weight tiles. A weight generally has one consumer during this step. [New grouped dot](../kernels/deepseek_v41_decode/decode_expert.mbt) queues two 128-bit load groups per participating lane and one shared staging tile per warp. The old three-stage asynchronous transfer used LDGSTS and DEPBAR. The new HB6 Gate/Up SASS shows LDG.E.NA.128. Keep K order, FP32 reduction and on-disk layout. |
| Group completion | `kernels/cuda/exl3_block/x3ld_epi.cu:192` uses the final arrival for epilogue work. `kernels/cuda/deepseek_v41/router_gemv.cu:187–221,251–277` can finish score reduction, selection and grouping together. | [Combine selection and grouping](../kernels/deepseek_v41_decode/experts.mbt) for one through six rows, one warp per row, one block. Preserve tie-breaking and slot order. Saves 40 launches per full target pass. The router matrix multiply and shared expert path remain separate. |
| Dense and vocabulary | `kernels/cuda/exl3_block/dense3.cu:41–84,126–158` packs adjacent tiles for register extraction and shuffle. `src/cuda/exl3_block_dense.zig:19–39` chooses split K by shape. | The independent HB12 two-column-tile variant needs three uint4 loads for four K steps and a predecessor shuffle. Even with weight streaming hints the unpacking path lost time. Kept the old vocabulary kernel. No persistent weight conversion. |
| Communication | `src/families/deepseek_v41/block.zig:430–562,721–739`, `block_attn.zig:213–236` combine projections and support BF16 exchange in R1. `block_prefetch.zig:177,205,215` moves future reads into otherwise exposed waits. | At six rows, two reductions per layer over 40 layers transfer 2,457,600 elements per rank, or 9.375 MiB of FP32 partials vs 4.6875 MiB at BF16, excluding protocol overhead. [Exchange](../cmd/deepseek_service/forward.mbt) keeps FP32. Network bytes alone cannot measure waiting for the slower rank. Measure rank arrival skew and time until both consumers can run before changing precision. |
| Drafts | `src/families/deepseek_v41/dspark_slots.zig:484–509` chooses widths 3 or 5. | LunaFlux evaluates five draft slots then clips the suffix by confidence. On the old code case, copying produced 37 matches out of 146 over 30 steps and neural proposals yielded 446/739 over 215. Workload and selection bias matter. A lower copy hit rate alone does not establish a win from disabling copy. |

## Three paired experiments

Testing used isolated rank 1 on an idle physical GB10. Each unit had a 32 s deadline, 1450 MiB memory cap, no swap, and at least 4,300,000 KiB available before launch. The [pair driver](../benchmarks/gpu_pipeline/deepseek_prefill_pair.cu) ran opposite orders alternately, using CUDA events after warm-up and comparing the output buffers byte-for-byte. Synthetic tensors, same sizes as serving, no user inputs. Frozen module `8d3b41dd0d7f`. Probe-only modules `5900e483b286` and `c33eb4505f6e`. Final measurements compare the shipped module to frozen.

1. **Expert reads, accepted.** Header counts give 9,216 HB5 and 36,864 HB6 target matrices, equivalent to 8 and 32 layers. For each format add Gate/Up and Down, then weight by those counts. With 36 distinct experts, 61 paired repetitions give 11.26 ms saved at 40 layers. Removing the special weight cache policy while retaining the load schedule and activation hint gives 10.82 ms. Most improvement survives. This does not isolate register pipelining from the activation change. No bandwidth or stall counters were available.
2. **HB12 vocabulary, rejected.** Two 27-pair tests of 5120 × 64640 per rank with 505 blocks. One row went from 0.96749 to 1.07504 ms and six from 1.01155 to 1.15286 ms. The hinted version still cost 0.016–0.045 ms extra across widths. The paired driver's `lanes` mode requires an experimental packed-weight module. Production modules consume the original layout.
3. **Routing, accepted.** 111 pairs per shape including ties, random text and mixed visual rows. On the final module, six regular text rows took 13.18 vs 9.02 µs per layer, about 0.166 ms saved over 40 layers. Launch gaps in a captured graph can differ.

The [overlap sweep](../benchmarks/gpu_pipeline/deepseek_expert_timing.cuh) keeps the physical launch grid while repeating 0, 2 or 6 experts across rows. Final module, 41 pairs per shape. These are sums of medians for the two kernels on one GPU. They cannot be added to the live timing or treated as a profile of a real request.

| Target rows | Distinct experts per layer | Before ms over 40 layers | After ms | Saved ms |
|---:|---:|---:|---:|---:|
| 1 | 6 | 4.883 | 3.769 | 1.114 |
| 2 | 12 | 16.123 | 12.778 | 3.345 |
| 2 | 10 | 12.377 | 10.034 | 2.343 |
| 2 | 6 | 4.836 | 3.854 | 0.982 |
| 3 | 18 | 26.12 | 20.463 | 5.657 |
| 3 | 14 | 18.545 | 15.44 | 3.105 |
| 3 | 6 | 4.9 | 3.947 | 0.953 |
| 4 | 24 | 35.386 | 27.813 | 7.573 |
| 4 | 18 | 25.242 | 20.5 | 4.742 |
| 4 | 6 | 5.243 | 3.968 | 1.275 |
| 5 | 30 | 44.926 | 34.662 | 10.264 |
| 5 | 22 | 32.223 | 26.024 | 6.199 |
| 5 | 6 | 5.572 | 4.211 | 1.361 |
| 6 | 36 | 53.092 | 41.568 | 11.524 |
| 6 | 26 | 38.562 | 30.173 | 8.389 |
| 6 | 6 | 5.869 | 4.477 | 1.392 |

On the final module all 68 expert and 18 routing comparisons matched exactly. Compute Sanitizer memcheck, initcheck, synccheck and racecheck passed on the six disjoint expert cases and 18 routing cases, one timed pair plus warm-up per shape. Linux native check with warnings denied passed. Focused tests 72/72. Native suite 5,761/5,771. All ten failures match the baseline GLM tests.

**Why overlap matters.** From the [packed expert indexing](../kernels/deepseek_v41_decode/grouped_moe.mbt), the logical compressed dot weights on one rank for U distinct experts in every layer cost `U × 3 × 5120 × 1152 × (8 × 5 + 32 × 6) / 16` bytes. At U=36 this is 9.24 GB. At U=6 it is 1.54 GB for exactly the same number of verified rows. For 36 distinct experts the implied payload rate rose from 174 to 222 GB/s. This is a ratio of useful bytes to CUDA event time. It excludes scales and says nothing directly about actual DRAM traffic. Identical or contiguous draft positions often use overlapping experts. The service does not log per-layer U. Use the paired sweep to quantify sensitivity, never to infer the actual U of a customer request.

## Production release

The normal LunaNexa management operation accepted the idle switch at about 01:18:39 China time. Rank 0 reported the runtime plan by 01:21:42 and management reported ready at 01:21:54. Both ranks matched host `133ed3e0bf3b352fd0b8272e351cd2e8204008afa8842d5fd2eb733d0c64a170` with zero automatic restarts. The manifest pins AOT device module `b32ba1d1a1dde02588416dd567c21612e8743a4c18636aba8ea8869c7794f79d`. The previous `276139a2` host and matching `8d3b41dd` module remain selectable together via rollback. The Qwen deployment was outside the change. The old version's cache store is retained separately. No existing cache index was claimed on the new release.

The actual path uses [row-based dispatch](../cmd/deepseek_service/expert_tile.mbt) in [service layers](../cmd/deepseek_service/prefill_layers.mbt) for TP verification at 1–6 rows. The prepared module implements `select6_jobs`, `mat_moe_gu_hb5/6` and `mat_moe_hb5/6`. The HB8 draft projections use the same grouped dot with their own router. The request counters include all six widths. No per-symbol GPU tracing was active during the measurements.

| Workload | Previous | Current | TensorFold archive |
|---|---:|---:|---:|
| Input, loopback to first token, token/s | 2334.89 | 2329.87 | — |
| Input, HTTPS to first text, token/s | 2157.30 | 2168.81 | — |
| Ordinary six, loopback decode, token/s | 51.61 | 54.50 | — |
| Mixed eight, loopback decode, token/s | 54.86 | 58.18 | 79.60 |
| Mixed eight, ms/step | 55.53 | 52.36 | 40.50 |
| Repeat 196, loopback decode, token/s | 93.98 | 99.22 | 137.77 |
| Repeat 196, ms/step | 62.88 | 59.55 | 42.89 |
| Code, loopback decode, token/s | 48.47 | 51.15 | 82.50 |
| Code, HTTPS first-to-last text, token/s | 48.00 | 50.92 | — |
| Code, HTTPS service aggregate, token/s | 47.80 | 51.03 | — |

Loopback decode counts through the end frame. Decode medians use three measured repetitions except for the one archived TensorFold code case. Each eight-case series drops the first warm-up sweep. Mixed time fell from 3609.3 to 3403.4 ms per 198 tokens after first text. The input rates divide 43,077 tokens by six summed first-token or first-text times. No clear prefill gain. HTTPS code TTFT was 511/814/517 ms then 507/465/459 ms. The new decode intervals were 14460/14276/14175 ms. No user prompts, outputs or credentials in the new results.

## Where the milliseconds went

Each code case completed 728 tokens in 245 steps, 483 of 885 drafts accepted. All three HTTPS runs combined, 735 steps, server time after first token fell from 45,761 to 42,738 ms. Target verification fell from 42,032 to 39,033 ms, neural drafting from 3,677 to 3,661 ms. **4.08 of the 4.11 ms saved per step sit in verification**. This includes computation and waits in the timed operation. A and C shipped together. There was no production A-only vs C-only run.

| Rows checked | Calls | Before ms/call | After ms/call | Contribution to mean ms saved per step |
|---:|---:|---:|---:|---:|
| 1 | 3 | 35.33 | 34.00 | 0.005 |
| 2 | 48 | 42.48 | 40.90 | 0.103 |
| 3 | 138 | 48.39 | 45.49 | 0.546 |
| 4 | 147 | 53.48 | 49.90 | 0.716 |
| 5 | 105 | 60.03 | 55.59 | 0.634 |
| 6 | 294 | 64.78 | 59.59 | 2.076 |

The widest calls are 40% of the steps and account for 1,526 of 2,999 ms of verification savings. On the repeat control the server spent 5,343 ms verifying and 555 ms drafting over 99 steps. Even completely hiding draft time would leave about 53.97 ms in verification alone, above the archived 42.89 ms for a whole step. On code, the archived engine also advanced 697/204 = 3.42 visible tokens per step versus our 727/245 = 2.97. Holding our progress fixed at its 41.41 ms would give 71.66 tokens/s. Holding our 58.15 ms fixed at its progress would give 58.76 tokens/s. These arithmetic scenarios are indicative. Outputs and counting boundaries differ.

Next measure per-rank arrival, publish and first-consumer times for the 80 reductions, in a separate diagnostic build. The serving path does three launches per reduction in [forward.mbt](../cmd/deepseek_service/forward.mbt). A 10 µs reduction in exposed wait across all 80 would save 0.8 ms per step. To explain the full 16.66 ms control gap through reductions alone would require **208 µs extra per reduction**, a falsifiable threshold. Record actual distinct expert counts and dense/split-K costs alongside this, then repeat uninstrumented. Current results establish neither that link bandwidth is saturated nor how much each TensorFold feature saves.

## Acceptance

All 26 deterministic answers were byte-identical to the previous release. 22 were correct and zero-based 12, 15, 16 and 21 stayed incorrect. Code outputs were measured without executing generated programs. The 131,072 output-budget request ended normally after one token. This checks admission only. The 4,859-token repeat reused 4,608 tokens, reducing first text from 4,691 to 578 ms. Two public eight-session rounds returned 16/16 valid completed streams. The second sampled eight active decoders, eight identified sessions and zero queued. Both deployments advertise 524,288 input, 32,768 default output, 131,072 max output, 8 lanes and shared KV. No full-window generation or cross-tenant cache sharing was tested.
