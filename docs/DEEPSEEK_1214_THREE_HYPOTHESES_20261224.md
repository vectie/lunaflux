# DeepSeek 1214 · three decode hypotheses · 2026-12-24

The measured decision is **keep 16-way K splitting and five neural draft rows**. The largest timed interval covers the expert block. The 80 target publishers alone cannot explain the archived TensorFold gap. The [numeric record](DEEPSEEK_1214_THREE_HYPOTHESES_20261224.json) contains per-run counters, paired projection results and per-step timing summaries. No prompts, answer text or credentials are needed to audit it.

[Source comparison and earlier measurements](DEEPSEEK_1214_TENSORFOLD_DECODE_20261224.md) identify the staged TensorFold source and recipe. This study uses that same source for hypotheses. The archived TensorFold control (42.89 ms per step with a 32K pool) and the previous LunaFlux control (59.55 ms with a 512K context) differ in configuration and counting boundaries. The 16.66 ms difference is a scale reference. There is no fresh TensorFold run here.

Use the frozen 133ed3e0 host and b32ba1d1 device source for the control. The separate [register prefetch study](DEEPSEEK_1214_DENSE_DECODE_20261224.md) changes the generated CUDA. Leave that optimization out for this comparison. The [diagnostic patch](../benchmarks/gpu_pipeline/deepseek_study_1214.patch) changes both the host and kernel ABI. Apply it in a disposable build tree and build both artifacts together. The paired diagnostic was 025739af with a1d1b6fe. It retained 8 lanes, 524,288 context, shared KV and 131,072 maximum output. The single-request comparisons exercise short prompts.

## 1. Are 80 rank rendezvous responsible for the gap?

TensorFold's `zig/src/families/deepseek_v41/block.zig:721–740` permits BF16 reduction in R1, and `block_prefetch.zig:177–215` can issue future reads. LunaFlux's [target path](../cmd/deepseek_service/forward.mbt#L92) packs, publishes and adds FP32. Time the [publisher](../kernels/deepseek_v41_decode/tp.mbt#L7) on both GPUs around exchange_pair. This includes system fences and the [CPU proxy](../internal/nccl/roce_tp2.c#L152) wait. It excludes pack and add. No precision change was necessary to measure this interval.

| Task and draft cap | Paired samples | Sum of publisher envelopes | Arrival difference | After both arrive | First-site rank 0 lead |
|---|---:|---:|---:|---:|---:|
| Repeat, five | 24 | 4.014 | 2.663 | 1.349 | 0.872 |
| Code, five | 111 | 4.328 | 3.050 | 1.284 | 0.850 |
| Code, three | 132 | 3.676 | 2.608 | 1.055 | 0.831 |

Values are independent medians in ms per sampled target call. Each site spans the earlier entry to the later exit. The two components sum exactly before aggregation. A rank arriving early is often waiting for work still running on the other GPU. Removing that wait cannot automatically save the elapsed compute. Once both arrive, the repeat control spends a median 16.86 µs per site averaged over 80 sites. Even the full 4.014 ms envelope averages only 50.17 µs per site, versus the 208.25 µs needed to account for 16.66 ms. These timings cannot establish bandwidth saturation or predict a BF16 speedup.

### Reconstruct the timeline

- Read low 32 bits of device globaltimer in ns. Take differences modulo 2³² relative to each rank's first event within the same call. Pair by the first transport sequence and check every one of 80 sequence numbers and the row count. The extra two Engram exchanges at each of layers 1 and 14 account for the two sequence gaps. The fixed 80-site ring is sampled after the target graph, avoiding a host read at each site.
- Keep full 40-layer calls of up to six rows with starting position divisible by eight. All 267 measured samples matched (21,360 paired sites). Warm-up and the short suite are excluded. The three-draft repeat advanced four rows at a time from position 26 and never hit the sampler. It has throughput data only. This deterministic sample can favor particular row counts.
- With rank intervals [a,b] and [c,d], a constant relative clock shift h within one call must satisfy max(a−d) ≤ h ≤ min(b−c) across its sites because neither side finishes before its peer publishes. Use the midpoint. Sum |a−(c+h)| for arrival difference and max(b,d+h)−max(a,c+h) after both arrive. For bounds, evaluate each sum at both endpoints and all in-range entry and exit crossings. Each is piecewise linear. For the repeat, median half-width of h was 14.98 µs. The median sum bounds were 2.60–3.58 ms for arrival, 1.34–1.79 ms after arrival and 4.01–5.04 ms for the envelope. These are clock-alignment bounds under the constant-offset assumption, not confidence intervals.
- For a non-overlapping timeline take the later entry and later exit at every publisher. The 40 intervals from attention exit to expert entry include residual work, routing, shared and routed experts, merging and packing. The 39 reverse intervals contain subsequent attention work, including other operations between sites. The [layer order](../cmd/deepseek_service/forward.mbt#L248) and [expert exchange](../cmd/deepseek_service/prefill_layers.mbt#L341) identify the boundaries.

| Task | 40 expert-side intervals | 39 attention-side intervals | Post-arrival | Timed span |
|---|---:|---:|---:|---:|
| Repeat, five | 30.86 | 17.23 | 1.35 | 49.40 |
| Code, five | 32.65 | 18.37 | 1.28 | 52.12 |
| Code, three | 27.48 | 17.85 | 1.05 | 46.19 |

The first attention work, final head, drafting and host-side processing fall outside this span. Arrival skew overlaps the work already counted. The first-site lead is much larger than a typical exchange. [verify_rows and stage_local](../cmd/deepseek_service/pair.mbt#L280) send token IDs, perform local table reads and stage input before graph execution. This trace cannot separate dispatch, those reads and first-layer processing. To isolate the expert interval next, split it at router completion, gate/up, merge and down projection. Compare at matched distinct expert counts before changing scheduling or precision.

## 2. Is merging 16 partials more expensive than the split computation?

TensorFold's `zig/src/cuda/exl3_block_dense.zig:19–39` picks splits by shape. The small set of targeted LunaFlux [shapes](../cmd/deepseek_service/project.mbt) uses [16 splits](../kernels/deepseek_v41_decode/split.mbt#L14) for Q-A, KV, O-A and O-B. Q-B is direct. Test two implications separately.

**How expensive is the merge?** Run the frozen AOT module on both sides of the [pair driver](../benchmarks/gpu_pipeline/deepseek_projection_pair.cuh). All five synthetic projection inputs are independent. Compare the full six-row HB10 graph with the same graph missing the four merge launches. Then compare the latter graph with one missing the four split launches too. All five transforms and direct Q-B remain. Check the retained results and partials, and require every byte in omitted destinations and guards to keep its sentinel. These incomplete graphs measure incremental cost only.

| Removed work per layer | Paired µs | × 40 layers |
|---|---:|---:|
| Four merges | 10.04 | 0.401 ms |
| Four split multiplications, including partial writes | 189.54 | 7.582 ms |

13 measured pairs per trial, 16 consecutive passes per timing, five trials, both rank offsets on one idle GB10. For each trial average the two rank-specific medians and take the median paired difference across trials. The merge accounts for about 4% of the full chain, well below the split kernels. This subtraction includes launch and cache effects. It cannot separate memory reads from arithmetic, or measure the benefit of eliminating partial writes through fusion.

**Does a smaller split count win?** Recompile the frozen generated CUDA twice, changing only the 16 in `Slice::s` to 8 or 4. Match the physical launch height and keep merge consistent with each device module. Measure all five transforms and projections with the same burst procedure, seven measured pairs per trial. Results include one through six HB10 rows and five HB8 draft rows. The six-row paired medians are below. Each candidate has its own control.

| Parts | Control µs | Variant µs | Extra ms across 40 layers | Changed values, rank 0 | Worst site relative L2 |
|---|---:|---:|---:|---:|---:|
| 8 | 235.33 | 235.84 | +0.019 | 28,817 / 164,352 | 1.333e−4 |
| 4 | 242.84 | 262.51 | +0.798 | 30,160 / 164,352 | 1.333e−4 |

Halving the split count halves the logical partial write volume. It also halves the number of independent split blocks. Eight parts were effectively tied at six rows, four were slower. Every other measured width had a positive median cost delta too. Final FP32 and BF16 outputs were compared without comparing incompatible partial arrays. The different sums affect final bits. Neither version was selected for serving. No claim is made about output quality from this offline test.

```sh
./pair frozen.cubin frozen.cubin 13 cost-merge
./pair frozen.cubin frozen.cubin 13 cost-split
./pair frozen.cubin split8.cubin 7 split8
./pair frozen.cubin split4.cubin 7 split4
```

Here `pair` is [deepseek_prefill_pair.cu](../benchmarks/gpu_pipeline/deepseek_prefill_pair.cu) built as C++17 against the CUDA Driver API. CUDA images are compiled for sm_121a. The offline tests used only the idle second GPU with a 32-second unit limit, 1,450 MiB memory cap and swap disabled. Test artifacts on the worker were removed.

## 3. Would computing only three drafts increase generation speed?

TensorFold's `zig/src/families/deepseek_v41/dspark_slots.zig:484–509` selects three or five by confidence. The deployed [DSpark graph](../cmd/deepseek_service/draft_graph.mbt) computes five and [clips using confidence](../cmd/deepseek_service/pair.mbt#L354). The diagnostic switches actual graph shape, including the bidirectional window, router, MoE, output head and Markov steps. It keys the graph by lane and width and sends the width to the other rank. The independent copy path still permits five proposals. With a seed, even the three-draft variant can therefore verify six rows. This compares fixed neural widths, leaving a per-step adaptive policy untested.

Each request used one fixed greedy case, one sequence on rank 0 over loopback through the real two-rank service. Both timed configurations include the diagnostic probes. Warm both widths with one repeat each. Then run repeat and code in order at 5, 3, 3, 5, 5, 3. Run the eight short cases at 5, 3, 3, 5. All 44 measured responses finished with HTTP 200, nonempty text, end frame, and identical text per case. This checks equivalence on those cases, not general correctness. No generated code was executed.

| Case | Neural rows | Steps | Tokens advanced per step | ms/step | Decode token/s |
|---|---:|---:|---:|---:|---:|
| Repeat 196 | 5 | 33 | 5.909 | 58.96 | 100.23 |
| Repeat 196 | 3 | 49 | 3.980 | 51.95 | 76.61 |
| Code 728 | 5 | 245 | 2.967 | 57.99 | 51.17 |
| Code 728 | 3 | 279 | 2.606 | 53.48 | 48.72 |
| Short eight | 5 | 65 | 3.046 | 53.52 | 56.93 |
| Short eight | 3 | 67 | 2.955 | 50.93 | 58.03 |

Rate per run is the sum of (completion count − 1) divided by summed seconds from first text through end frame. Report median of per-run rates. For two short sweeps this averages the two rates. A one-token response contributes time and zero extra tokens. The sample readback depends on position. Three-draft repeat avoids that overhead and still loses.

On code, neural cost per call fell from 5.63 to 4.81 ms. There were 215 vs 240 neural calls and 30 vs 39 copy steps. Overall acceptance improved from 483/885 to 449/807 as fewer proposals were attempted, yet fewer tokens advanced per step. At 279 steps the three-row graph would need to average at most 50.93 ms per step to tie the five-row 14.208 s decode. It took 53.48 ms. The short-suite advantage of about 1.9% has only two samples per setting and overlaps run variation. A global change is unwarranted.

### Correctness and reproduction

The [CUDA Driver test](../benchmarks/gpu_pipeline/deepseek_draft_width.cuh) checks the three-row gate, compares the five-row path with the frozen module and compares dynamic three-row attention with a separately compiled fixed three-row kernel. For the latter, change both attention window expressions from nw+5 to nw+3 in the frozen generated CUDA. Compare both rank offsets at positions 1, 127, 128 and 1025. All eight shapes matched their corresponding fixed-width implementations exactly. The scalar and quad attention variants use different reduction orders. A strict scalar comparison found differences, with maximum relative L2 of 9.36e−9 for three and 9.38e−7 for five. The separate fixed-width control resolves this ambiguity. Compute Sanitizer reported zero errors and zero leaks on the three-row comparison.

```sh
./pair frozen.cubin study.cubin draft-width
./pair fixed3.cubin study.cubin draft-three
```

The isolated diagnostic checks the leader's private ~/.config/lf1214-draft-width at turn start. A single byte 3 selects three rows. Absence selects five. The marker was removed after each trial and the serving release has no such switch. The diagnostic native check passed with warnings denied, 72 targeted tests passed and the full suite passed 5,761 of 5,771. The same ten GLM / packed MoE failures occurred on the frozen baseline.

## Return to service

The release manager switched only the enterprise pair. It accepted rollback with zero active or waiting requests. At 02:09:40 CST the leader was ready. Both ranks were back on 133ed3e0, zero automatic restarts. Both role manifests verified. The management page again offers rollback to 276139a2. The public stream with a 131,072-token allowance returned HTTP 200, the expected token and the end frame. This only checks admission and a short answer. A final uninstrumented loopback repeat and code match returned identical text in 33 and 245 steps, 99.91 and 50.39 token/s respectively. These two single runs are post-restore checks. Public Qwen was untouched.
