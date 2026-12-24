# 1214 verification cost on two GB10s · 2026-12-24

Retain the 524,288 input, 32,768 default and 131,072 output ceiling. Eight lanes, shared prefix storage, full routed target and greedy verification stay enabled. No replay of generated replies or extra clock settings. The offline probes use synthetic tensors, with the serving weights left untouched.

## Offline pairs

[Per-kernel medians and exact comparison sizes](DEEPSEEK_1214_DECODE_20261224.json) come from `benchmarks/gpu_pipeline/deepseek_prefill_pair.cu` and the two timing includes. Linux AArch64 host binary, AOT CUDA sm_121a, rank 1 physical GB10 in a separate context while the server was idle. Each probe had a 32 s / 1450 MiB user unit with swap disabled and at least 4,300,000 KiB available before launch. Each timing uses alternating AB/BA CUDA events, skips warm-up and checks the whole destination on warm-up and final pair, restoring mutated queries for each launch. The counts below exclude the warm-up. No throughput counters were available. Access-pattern explanations are hypotheses from source and SASS.

| Measurement | Pairs | Device artifact SHA-256 prefix | Result |
|---|---:|---|---|
| frozen A | — | b89e5a7d48f3 | original weight order |
| v32 / p32 | 61 / 39 | 0196f1c7d352 | reject |
| v128 / p128 | 61 / 39 | 3d3fd4b7e8d6 | reject |
| d1 | 71 | a578838dba1e | alternate reduction unroll |
| d2 | 71 | daabff33161b | paired BF16 loads and stores |
| vt | 71 | 8d3b41dd0d7f | d2 with explicit tiled Markov symbol names |

**Expert layout.** For 36 distinct experts, group the N dimension into 2 or 8 adjacent 16-channel tiles, swapping the outer N groups and K tiles offline. Keep each scale vector unchanged. The working hypothesis was better locality in the K loop. The 32-channel variant reduced HB5 32-member Gate/Up and Down times from 0.92131 / 0.48304 to 0.82915 / 0.44547 ms. HB6 Gate/Up increased from 0.92336 to 0.94794 ms. Six-row decode Down increased across all three formats with either layout. For 128 channels the increases were 7.7–12.5%. No expert layout changes selected. A one-member-per-expert benchmark cannot predict actual per-layer fan-out.

**Markov head.** The original per-word 128-bit load accesses adjacent 512-byte rows across the warp. The host transposes 32×32 tiles of 16-byte vectors during upload of each 64,640-word half. The 16 MiB read buffer and both rank boundaries align to whole tiles. The inner product still reads each vector in its original order. The new cubin exports only `markov_tiled_bias_*`, and the TP service checks the symbol before opening the peer. Weights on disk remain row-major. A CPU reference validates every byte, both boundaries and an untouched staging tail. The independent CUDA harness packs by direct indexing instead of the service's in-place swaps. For vt, the sum of five projection medians dropped from 1.30784 to 0.69149 ms. The rest of drafting is excluded from that sum.

**Four-head attention.** Pad the shared weight rows by four floats, unroll the divisor accumulation and assign adjacent BF16 values to each thread using one 32-bit read. Keep each output's FP32 order. Positions 0, 54, 128, 384, 800 and 4096 crossed with 1, 4 and 6 rows all matched, including untouched bytes. At 4096 and six rows, 96.13 → 92.16 μs. At 54 and one row, 22.34 → 24.38 μs. This includes a short-input regression. The final 23 cases also passed three pairs under Compute Sanitizer memcheck with full leak checking, 0 errors and 0 leaked bytes. Profiled durations are excluded.

**Host path.** One backwards suffix search replaces up to ten length scans. The service consumes that proposal once. A length-first reference covers history and prediction buffers, overlapping candidates, most-recent ties, clipping and an empty final proposal. For eight or more steps a single line reports DSpark calls and elapsed milliseconds, copy calls / offered / matched, and `wN=calls/hits/ms` for N verified rows. Hits include a verified EOS. Public delivered acceptance still excludes EOS. Timers begin inside the lane lock and cover the respective host operations, including GPU and peer waits. No tokens or text are logged.

Linux native checks passed with warnings denied. 71/71 focused tests, 5,760/5,770 full tests. All ten failing GLM cases matched the previous run. The paired artifact was rebuilt from the post-format service and its exported CUDA compared byte-for-byte with the candidate source.

The paired fixture also passed initcheck and synccheck with zero errors and racecheck with no hazards. One alternating pair per shape plus warm-up under each tool. All remote trial binaries were removed from the test directory after collecting their results.

## TP2 serving check

At approximately 00:48:37 CST the idle pair accepted the standard release switch. Both serving processes were ready by 00:51:50. API release status shows the previous build as the rollback target. The host SHA-256 is `276139a236a683dcd2f47f0ecf8eee5376ffad1d8539b207fdf1818e56a393d2`. The matching device module is `8d3b41dd0d7f07fe34fff1341dcb7b286cc6c892244deaee8af5dea9372a021c`.

| Sweep | Before | After | Reference or goal |
|---|---:|---:|---:|
| Cache-disabled input, rank 0 loopback, token/s | 2,321.27 | 2,334.89 | 2,500 |
| Same retrieval via HTTPS, token/s | 2,175.83 | 2,157.30 | — |
| Mixed eight, loopback decode, token/s | 54.11 | 54.86 | 75 |
| Coding via HTTPS, first through last text, token/s | 46.82 | 48.00 | 70 |
| Coding via HTTPS, server decode, token/s | 47.53 | 47.80 | — |
| Coding via loopback, through end frame, token/s | — | 48.47 | — |

The small speed changes are descriptive. These separate sweeps do not isolate clocks, gateway jitter, or individual kernel effects. No material public cold-prefill improvement. The three loopback coding runs took 15,290.9 / 14,967.7 / 15,000.4 ms after their first token. The three HTTPS runs took 15,383 / 15,115 / 15,146 ms after first text. All six were 52 → 728 tokens with 245 steps and 483/885 drafts delivered. The 26 deterministic checks matched the previous bytes, 22 passed and zero-based 12, 15, 16, 21 remained incorrect. Generated code was not executed.

**What dominates.** Across the three HTTPS coding runs the service spent 42,032 of 45,761 ms in target verification and 3,677 ms in 645 neural drafts. Of 438 copied draft tokens only 111 matched. Each request had 30 copy steps and 215 neural steps. Width and time correlate with the work itself. Cutting off proposals indiscriminately could increase the number of expensive target evaluations.

| Target rows | Calls | Matched rows | Total ms | Mean ms |
|---:|---:|---:|---:|---:|
| 1 | 3 | 0 | 106 | 35.33 |
| 2 | 48 | 15 | 2039 | 42.48 |
| 3 | 138 | 147 | 6678 | 48.39 |
| 4 | 147 | 267 | 7862 | 53.48 |
| 5 | 105 | 279 | 6303 | 60.03 |
| 6 | 294 | 741 | 19044 | 64.78 |

The 196-token counting control removes acceptance as an explanation. All three repeats used exactly 33 steps with 162/162 matches, as did the historical TensorFold 32K run. Median wall time after the first token was 2,075 ms vs 1,415 ms. Local aggregate over 99 steps was 5,679 ms of target verification and 541 ms of draft work. Even removing all drafting time leaves ~57.4 ms per step vs TensorFold's 42.89 ms for the whole step. At constant progress the mixed and code targets require 40.62 and 42.39 ms per step. Next isolate TP reduction waits, distinct expert loads and the fixed dense work per step separately. Keep traffic and KV capacity fixed. See the adjacent LunaNexa output release record for timings by sample and the public zero-to-hit and eight-lane checks.
