# DeepSeek 1214 · TP2 prefill correctness

Direct routed expert packets with dense prefill reached **2,146.66 input tokens/s** in one pass on two GB10 Sparks, up 5.56% from the previous dense build. All 29 answers and stop reasons matched, including the same five errors. Reaching 2,500 requires saving another 945.4 ms across the two timed inputs. [Client responses, server records, checks and artifact identities](DEEPSEEK_1214_EXPERT_FIX.json)

| LunaFlux build | 4,859 first content | 9,500 first content | Effective input tokens/s | Short | Long | Total |
|---|---:|---:|---:|---:|---:|---:|
| 035c29296 · archived | 4.100 s | 7.792 s | 1,207.45 | 16/20 | 7/8 | 23/28 |
| 4935b6c7e · archived | 3.549 s | 6.799 s | 1,387.61 | 16/20 | 0/8 | 16/28 |
| 127a1a8ee · repaired experts | 3.612 s | 6.721 s | 1,389.63 | 16/20 | 7/8 | 23/28 |
| d3204b271 · fused reduction | 10.592 s | 20.478 s | 462.15 | 16/20 | 7/8 | 23/28 |
| 143feb315 · saved RX slot | 2.512 s | 4.765 s | 1,973.20 | 16/20 | 7/8 | 23/28 |
| 64-row expert trial | 2.525 s | 4.771 s | 1,968.06 | 16/20 | 7/8 | 23/28 |
| 32-row resident Q trial | 2.930 s | 4.782 s | 1,861.90 | 16/20 | 7/8 | 23/28 |
| 128-row Engram and packed HC | 2.430 s | 4.631 s | 2,033.56 | 16/20 | 7/8 | 23/28 |
| Direct routed expert packets | 2.308 s | 4.381 s | **2,146.66** | 16/20 | 7/8 | 23/28 |

Revision `4935b6c7e` hit the output limit on every long case. The expert repair in `127a1a8ee` recovered the seven lost answers. Both later builds returned `6724,8159` on both timed prompts and stopped normally on all 29 requests. The new tests used LunaFlux exclusively, one pass per revision.

The original errors remain on q12, q13, q15, q16 and q21. For q21 the answer was 36 instead of 38. This fixture tests answer recovery and short lookups. It cannot establish general capability.

## What changed

- [Down projection](../kernels/deepseek_v41_decode/packed_prefill.mbt) uses the same local channel in Gate, Up and the full SU vector. Rank 1 starts at channel 1,152. Both paths use [the same clipped, BF16-rounded SwiGLU product](../kernels/deepseek_v41_decode/branches.mbt) before scaling. Previously both ranks read the low half of SU and the fused transform omitted the clipping and rounding.
- A warp transforms a 128-channel span in registers. The routed K32 fragments store the two groups of four FP8 inputs consumed by an MMA lane together. The shared expert keeps its own matrix layout.
- [Direct indexing](../cmd/deepseek_service/prefill_layers.mbt) processes up to 512 queries per stripe within the existing score allocation. It keeps all candidate keys, the original radix selection and tie order. The larger two-stage path keeps its original pitch. Engram uses parallel pack and receive around one RoCE publisher per stripe.
- A single 1,024-row replay strip no longer consumes a pair header. Paired TC32 attention uses independent windows. A strip that would overwrite one of the 127 preceding keys stages those keys first.

## Evidence and limitations

The untimed `verify` mode of [the CUDA driver check](../benchmarks/gpu_pipeline/deepseek_prefill_pair.cu) takes the working and repaired cubins. It uses 19 rows, six routed experts, opposite scale signs on the two halves, out-of-range activation values and a partial tile. Routed Gate/Up and Down products and the packed shared Down input matched byte for byte for both rank values. Direct key selection matched up to 16,384 keys. Compute Sanitizer on .178 reported zero errors and zero leaked bytes in this check. This isolates the tested tensors. It does not assign performance or accuracy deltas to individual changes.

The [client](../benchmarks/gpu_pipeline/cone_bench.mbtx) ran `quality`, `warm`, then `once` on .178 with .179 as the second rank. Same 1214 weights, TP2 split K, 2,048-row strips, packed FP8, 127-row replay, greedy sampling, no thinking, one lane, no prompt reuse. The test build used the established 16,384 input plus 16,384 output reservation with the production score and maxima strides. The 3,059-token warmup is excluded. Timing begins at request submission and ends at the first visible stream text. Model loading took about 180 s separately. The remaining four visible tokens took 125 and 132 ms including stream termination, about 31 tokens/s over eight tokens. These short answers cannot measure sustained decoding.

## Where the time went

The saved-address build used 7,277 ms for both first-content events. Its two server work intervals totaled 7,015 ms. Reaching 2,500 input tokens/s requires 5,743.6 ms or less in total. Cutting even the entire 262 ms of queue and other overhead would still leave 1,271.4 ms to remove inside prefill.

| Input tokens | Queued | Server prefill | Other time to first text | First text | Budget at 2,500 tokens/s |
|---:|---:|---:|---:|---:|---:|
| 4,859 | 0 ms | 2,438 ms | 74 ms | 2,512 ms | 1,944 ms |
| 9,500 | 1 ms | 4,577 ms | 187 ms | 4,765 ms | 3,800 ms |
| 14,359 combined | 1 ms | 7,015 ms | 261 ms | 7,277 ms | 5,744 ms |

The two fused builds differ in how they convey the completed receive address. Moving that lookup to the publisher removed 23,793 ms of server work. The saved-slot trial took 188 s to load weights and initialize before accepting requests. Startup is excluded from first-content times. This run does not establish the split of the remaining work between expert projections, attention and transport.

## Expert repair validation

The warning-denied native check and all 48 focused tests passed. The full native suite passed 5,732 of 5,742 tests. The ten failure records matched the archived GLM packed-expert and recurrent-decoder failures verbatim after sorting.

OCI packaging passed. The repository boundary check failed on telemetry, evidence checks and other modules, and the host's ripgrep lacked PCRE2. The CUDA ABI gate reported the same three oversized C files as before. Neither log identified a changed DeepSeek file. These failures prevent a clean repository-wide validation.

No production rollout or additional reference-engine run was performed. Both original services recovered all 31 cached entries per rank.

## Packed reductions on two Sparks

The first fused reduction (`d3204b271`) took 31,070 ms to first content across both timed requests. Server work rose from 10,051 to 30,808 ms, with zero queue time in both builds. The same 29 answers ruled out a different stopping pattern on these prompts. Each build ran once on the same two devices. These are independent single observations, without confidence intervals.

In [the original exchange](../cmd/deepseek_service/forward.mbt), strips above 512 rows use fixed 512-row metadata even for a partial final transfer. The pack and add kernels only visit the live rows. The publisher can therefore transfer stale padding. For example, a 762-row strip sent 1,024 rows per reduction.

The [candidate schedule](../cmd/deepseek_service/prefill_reduce.mbt) uses the launch height for the final transfer and fits 819 BF16 rows of 5,120 channels into each alternating 8 MiB receive slot. It combines expert summation with wire packing and consumes both contributions directly in the residual update. Attention still applies its Hadamard transform after summation. The expert path holds a local BF16 copy in existing output scratch and preserves expert order and both ranks' rounding.

The two fused trials set `LUNAFLUX_PREFILL_FP8=1` and `LUNAFLUX_PREFILL_PACK=reduce` on both matched ranks. Both sides check packed mode 2 before the first collective. Mode `1` retains the earlier 512-row schedule. Paired prompts and decode keep their existing paths. The candidate is disabled by default.

### Receive slot lookup

In the first fused build, `mat_reduce_scatter` and `tp_expert_scatter` read the same volatile doorbell word on every channel. Each kernel's SM121a disassembly contained `LD.E.STRONG.SYS` at offset 0x10. The count below implies 2,992,332,800 logical lane reads of the sequence number per rank. Hardware may merge requests.

The updated [publisher](../kernels/deepseek_v41_decode/tp.mbt) saves the acknowledged receive pointer in an eight-byte device allocation. The ordered stream finishes scattering before the next publisher overwrites that pointer. The new disassembly has no system-scope load in either scatter kernel. The actual network wait and system fences remain in the publisher. This changes the kernel arguments, so pair the executable with its matching cubin.

The [GPU comparison](../benchmarks/gpu_pipeline/deepseek_reduce_check.cuh) checks the saved address, then deliberately flips the doorbell parity after the reference add. Both residual streams matched the reference byte for byte on 127, 762, 820, 1,307 and 2,048 rows. Compute Sanitizer reported no errors or leaks on the RTX 2080. The full SM121a publisher and both consumers had no register spills.

The updated build passed the native check with warnings denied and all 50 focused tests. The full native suite passed 5,734 of 5,744. The ten failures matched the earlier GLM logs line for line after sorting. OCI packaging passed. The same three CUDA ABI file-length violations remain. The original eight-lane service resumed and each rank recovered all 122 cache entries after this trial. No update was deployed to the public endpoint.

### Work counted from the schedule

These counts cover only attention and expert reductions per rank for the two cold inputs above. The [plan test](../cmd/deepseek_service/prefill_reduce_wbtest.mbt) reconstructs the two encoder tails (762 and 1,307 rows) and the two 127-row decoder replays. It excludes both one-token heads, Engram and unrelated traffic.

| Operation | Previous | Candidate |
|---|---:|---:|
| Peer publications | 1,240 | 920 |
| Payload bytes sent | 6,185,779,200 | 5,984,665,600 |
| Kernel launches for reduction, combine and residual update | 4,320 | 2,760 |

Each of the ten strip or replay regions visits 20 layers. The previous plan used three launches per publication plus attention finish, expert combine and expert scatter once per layer per region. The candidate uses three launches per publication. A lower launch count alone cannot predict elapsed time.

### Original fused device check

The [untimed driver](../benchmarks/gpu_pipeline/deepseek_reduce_check.cuh) runs through `deepseek_prefill_pair reference.cubin candidate.cubin verify-reduce`. On .191, CUDA 13.1 compiled the applicable source through the projection kernels for an RTX 2080. The fixture supplied a completed peer with different contents in the two RX slots. For 127, 762, 820, 1,307 and 2,048 rows, both branches matched the legacy wire bytes and residuals exactly. Publication sequence, byte count and the word following each payload were checked. Compute Sanitizer memcheck reported zero errors and zero leaked bytes. The full native check and 57 focused tests passed.

The initial fused Spark AOT image compiled for `sm_121a` with SHA-256 `a924952b65532c39c2b7c943ba17c97e171ed971d32ce318e595a41ed7572aca`. The four new kernels compiled without register spills. For the two real peer runs, see `runs.reduce` and `runs.rxslot` in the JSON. Both used temporary loopback services. No production configuration was changed.

## Weight reuse in routed experts

The 32-row schedule reads and decodes an expert's EXL3 weights twice for 33–64 picks. The [wide schedule](../cmd/deepseek_service/expert_tile.mbt) groups up to 64 picks per expert, using seven bits for the count. Its [projection](../kernels/deepseek_v41_decode/mma_emit.mbt) uses four groups of eight when the count fits 32 and eight groups above that. Each group sees the same decoded K32 weights in the same accumulation order. Each slot retains its original destination. The expert set, routing scores, rank offsets and reduction order stay fixed.

Both ranks must agree on mode 3 (`LUNAFLUX_PREFILL_PACK=wide` with FP8 enabled). It includes the saved receive slot. Decode, paired lanes and strips below 127 rows retain their previous schedules. The 2,048-row encoder strip is unchanged. At six picks per row the upper bound on jobs in its launch grid drops from 768 to 576. These are grid limits, not active job counts. The SM121a compiler reports 128 registers per thread for the wide kernel and 80 for the original. Both versions avoid spills.

The untimed [driver check](../benchmarks/gpu_pipeline/deepseek_expert_check.cuh) runs `deepseek_prefill_pair reference.cubin candidate.cubin verify-wide`. The fixture sends 129 rows with six picks each to twelve experts. Six receive 1, 32, 33, 63, 64 and 65 picks, the others receive the respective complements. All 774 picks occurred exactly once. The fixture required 30 jobs with the original kernels and 18 with the new kernels. Both TP ranks and both HB5 and HB6 Gate/Up and Down outputs matched byte for byte on a GB10. Compute Sanitizer memcheck found no errors or leaks. The synthetic job counts do not describe routing on the real prompts.

### Single pass on the Spark pair

The [wide trial](DEEPSEEK_1214_EXPERT_FIX.json) used the same client binary and the same `quality`, `warm`, `once` sequence as the saved-slot reference. The service reported `wide_experts=true` on both ranks. Both passed the RoCE check. Startup on rank zero took 182 s. The 29 uncached responses matched the reference including all stop reasons. Twenty-eight were scored.

| Prompt | First content delta | Server work | Queue | Remaining four tokens with stream close |
|---:|---:|---:|---:|---:|
| 4,859 | +13 ms | 2,449 ms | 0 ms | 118 ms |
| 9,500 | +6 ms | 4,579 ms | 0 ms | 129 ms |

The 7,296 ms sum gives 1,968.06 input tokens/s, down 0.26% in one observation. The eight tokens after first content took 247 ms in total, identical to the earlier 32-row trial. This is too short to characterize sustained generation. Keep the saved-slot mode as the preferred path. The wider grouping stays diagnostic. The higher register footprint is a possible cost. Attribution requires a per-kernel timeline.

### Profiling within one pass

Use a named Nsight Systems session for the private service on each rank. Keep the existing model arguments, working directory and service limits. Prefix the executable with `nsys launch --session-new=<rank-session> --trace=cuda --cuda-graph-trace=node --wait=primary`. Keep profiling off for startup and the quality requests.

1. Start both sessions with `nsys start --session=<rank-session> --sample=none --cpuctxsw=none --output=<absolute-report-path>`.
2. Send the existing `warm` request once from rank zero. It has 3,059 prompt tokens and is excluded from the score and throughput.
3. Run `nsys stop --session=<rank-session>` on each rank and wait for both reports to finish writing. Check that the service is still healthy. Run the existing `once` pair with collection stopped. Preserve the profiling setup in the run metadata because the launcher can still affect performance.
4. After restoring the normal service, inspect each report with `nsys stats --report cuda_gpu_kern_sum --format csv`. Separate routed projections, attention, dense projections, transfer waits and remaining kernels. Compare rank durations within the same strip. Summing both ranks double counts concurrent work.

## Query reuse in TC32 attention

The [32-head attention kernel](../kernels/deepseek_v41_decode/attention_tc32.mbt) rotates Q in place. The query cannot be read until all eight warps finish that write. From this barrier onward each warp uses the same eight query fragments for every tile of 16 keys. Load the fragments once. Fill the two MMA operands directly from the same 16-byte aligned shared rows using `ldmatrix.x4` for K and `ldmatrix.x2.trans` for V. Keep the accumulation order, masks, online softmax and BF16 boundaries.

In the SM121a candidate the legacy loop from 0x3bb0 to 0x5790 contains 32 scalar query loads. The new loop from 0x3af0 to 0x52b0 contains zero. All 32 precede its first iteration. The resident kernel uses 24 LDSM instructions, 124 registers, 28,800 bytes of shared memory and no register spills. This confirms the instruction change. Global loads can hit cache, so these counts cannot measure the reduction in DRAM traffic.

The untimed [attention check](../benchmarks/gpu_pipeline/deepseek_attention_check.cuh) runs `deepseek_prefill_pair reference.cubin candidate.cubin verify-attention`. Both rank offsets on GB10 gave identical bytes for the rotated queries and outputs, including the inactive heads. The fixture covers 127 rows without pooled keys, 129 rows with pooling, a 1,024-row linear KV window and a 127-row replay crossing the ring boundary. Compute Sanitizer reported zero memory errors and zero leaked bytes.

### Result and selection

One LunaFlux pass on the same pair of GB10s used the same client and requests. Rank zero reached readiness in 186 s. Both ranks verified RoCE. The test binary routed single-request packed reductions to resident TC32. In the final selector this experiment requires `LUNAFLUX_PREFILL_PACK=resident` with FP8 enabled on both ranks. Peer code 4 distinguishes it from `reduce` (code 2), which retains the prior attention path. Paired requests retain their original kernels.

All 29 uncached answers and stops matched the saved-slot build. The same five cases failed. Combined first-content latency increased from 7,277 to 7,712 ms, a throughput change of −5.64%. The 4,859-token prompt accounted for 418 of the 435 extra milliseconds. On that request server work went from 2,438 to 2,855 ms. On the 9,500-token request it went from 4,578 to 4,591 ms. Both reported zero queue time. The eight tokens after first content took 252 ms including stream close. A single observation with the profiler launcher attached cannot separate a kernel regression from a transient or tracing overhead. Leave the candidate opt-in.

### Warmup timing by rank

Both reports were captured during the unscored 3,059-token warmup. Nsight Systems 2025.3.2 stopped collection on both ranks before the timed pair. The table includes 2,779 GPU kernels per rank from the first kernel through the last prefill `tp_expert_scatter`. This covers 2,048 and 1,010 input rows plus 127 replay rows. Final-token processing and generation follow this interval. Per-rank times overlap. [Recorded sums and trace hashes](DEEPSEEK_1214_EXPERT_FIX.json) are under `runs.qtile.build.traces`.

| Stage | Rank 0 ms | Rank 1 ms |
|---|---:|---:|
| Routed Gate/Up, grid X = 9 | 329.510 | 344.225 |
| Routed Down, grid X = 40 | 168.175 | 171.734 |
| Packed GEMMs | 182.290 | 181.898 |
| BF16 publication including peer wait | 181.690 | 127.712 |
| Engram projection | 148.983 | 145.495 |
| Mix logits | 128.331 | 128.386 |
| TC32 with replay | 63.149 | 63.028 |
| Other kernels | 299.099 | 303.152 |
| **Elapsed including gaps** | **1,566.061** | **1,548.571** |

The four Engram calls use [a 32-row FP16 to BF16 loop](../kernels/deepseek_v41_decode/prefill_tc.mbt). Two calls with 64 row tiles consumed 98.523 ms on rank zero and two calls with 32 tiles consumed 50.460 ms. Routed experts account for 31.8% and 33.3% of elapsed time. Query reuse alone addresses roughly 4% of this measured interval.

At the second strip, kernel 1,105 (`embed`) followed a 64.905 ms gap on rank zero and an 83.072 ms gap on rank one. Relative to the previous kernel's end, the first new CUDA API call started at +54.554 and +62.504 ms. Both ranks captured 1,688 launches. Ending graph capture took 0.027 and 10.185 ms respectively. At kernel 1,125, publication 121 took 18.804 and 0.690 ms. This is consistent with the earlier rank waiting for the later one. The API trace does not identify the CPU work before the first call. These measurements describe the warmup only.

The full native run passed 5,734/5,744 tests with the same ten prior GLM failures. After isolating the experiment behind the plan selector, the warning-denied check and all 50 focused tests passed. OCI checks passed. Seven existing MoonBit file-length violations and three CUDA ABI file-length violations remain outside the edited files. Both original eight-lane service ranks returned to active status and restored 129 of 129 KV entries each.

## Engram and branch mixing

On the prior warmup, Engram projection and mix logits took 277.314 ms on rank zero and 273.881 ms on rank one. The [dense prefill plan](../cmd/deepseek_service/cone.mbt) retains the saved receive pointer, 32-row routed experts and original TC32 kernels. Select `LUNAFLUX_PREFILL_PACK=dense` with TP2 and FP8 on both ranks. The peer checks plan code 5. Use a cubin containing all three new symbols.

- [Engram](../kernels/deepseek_v41_decode/dense_prefill.mbt) projects 128 input rows and 128 output channels per CTA. Two shared tiles stage FP16 weights and BF16 inputs with asynchronous copies. Eight warps read the tiles with matrix loads. Invalid input rows receive zeros and never store. Each rank still writes its own 12,800 channels with a 25,600-channel stride. FP16 conversion, K16 accumulation order and BF16 output rounding match the old projection. The SM121a kernel uses 94 registers and 40 KiB of shared memory without spills.
- [Branch mixing](../cmd/deepseek_service/packed_prefill.mbt) converts the two 24 × 20,480 FP32 matrices per backbone layer into three BF16 planes of eight channels at startup. This uses 78,643,200 extra bytes per rank (75 MiB). The original matrices remain available for decode. The [prefill kernel](../kernels/deepseek_v41_decode/prefill_tc.mbt) preserves the FP32 squared norm tree and fills channels 24–31 of the second MMA tile with zeros. In the candidate cubin, the unpacked and packed versions have eight static HMMA instructions each. The counts of LDG.E instructions are 81 and 33, and F2FP counts are 32 and zero. These static counts do not establish an equivalent reduction in memory traffic.

The [untimed check](../benchmarks/gpu_pipeline/deepseek_dense_check.cuh) uses `deepseek_prefill_pair reference.cubin candidate.cubin verify-dense`. The reference was the previous cubin's original `f16mv_tp_eng_mma32` and `mix_logits_mma16` symbols. All 25 mixing values per row matched for 127, 128, 129, 1,010 and 2,048 rows. Engram matched for both rank offsets across all 12,800 local channels at the three boundary lengths and the first 512 channels at the two longer lengths. The untouched peer half and one extra guard row were included. Compute Sanitizer memcheck on GB10 reported zero errors or leaked bytes.

### Dense trial on the two Sparks

The unprofiled run used the same client and 32,768-token test pool as the saved-slot reference. A single uncached sequence covered 26 quality cases, one excluded warmup and the two timed prompts. Each rank reported `dense_tiles=true`, `resident_attention=false`, `wide_experts=false` and 368 packed matrices occupying 3,544,186,880 bytes. Rank zero became ready after 185 s versus 188 s previously. The public service configuration stayed unchanged.

| Input tokens | First content before → after | Server work before → after | Queue | Remaining four tokens and close |
|---:|---:|---:|---:|---:|
| 4,859 | 2,512 → 2,430 ms | 2,438 → 2,354 ms | 0 ms | 113 ms |
| 9,500 | 4,765 → 4,631 ms | 4,578 → 4,441 ms | 0 ms | 122 ms |

The two first-content latencies sum to 7,061 ms. Backend work fell by 221 ms and the client sum fell by 216 ms. The remaining eight generated tokens took 235 ms including stream close, too short to estimate sustained decode throughput. Both prompts returned `6724,8159` with the same speculative acceptance counts and normal stops. All six other long cases also saw lower first-content latency.

On the 20 short prompts (13–35 tokens), median first content went from 191.5 to 190 ms, mean from 194.25 to 211.30 ms, and maximum from 268 to 380 ms. Eight were slower, including q15 at +195 ms. These sizes do not dispatch either new projection. This one pass cannot establish a cause or a repeatable tail-latency change. Keep `dense` as the opt-in reference for the next long-input experiment.

The warning-denied native check, all 50 focused tests and OCI packaging passed. The full native run passed 5,734 of 5,744 tests. The ten GLM failure records matched the prior run after sorting. The debt and CUDA ABI checks reported the same seven MoonBit and three native file-length violations. The original service resumed with eight lanes, and both ranks restored 132 of 132 cache entries.

### Remaining work

The measured end-to-end gap is 18.66% of the current first-content time. The earlier warmup places routed expert weights first for investigation. The [packet decoder](../kernels/deepseek_v41_decode/mma.mbt) rebuilds both halves after the packed FMA. In the dense SM121a cubin, the HB6 K32 body (offsets 0x0870 through 0x20a0) includes 65 PRMT, 71 SHF, 32 IDP, 16 HFMA2, 16 F2FP and eight QMMA instructions. Check whether retaining packed pairs removes redundant permutations while preserving the eight FP8 operand bytes per lane. These are static instruction counts. This run did not profile individual kernels or time another engine.

## Direct routed expert packets

The [grouped FP8 kernel](../kernels/deepseek_v41_decode/mma_emit.mbt) originally decoded four adjacent pairs per lane and exchanged them within a group of four lanes. The new reader starts at the two producing lanes instead. Consumers 0 and 2 read producers 0 and 1. Consumers 1 and 3 read producers 2 and 3. The second pair of consumers advances by HB bits, corresponding to two values. Two funnel shifts assemble a 64-bit window from the circular stream. For HB6 the final 16-bit code starts at bit 39. Clamp the unused last read to keep it inside the packet.

The byte sum, half-precision fused multiply-add and saturating FP8 conversion retain the original rounding. A packed half pair goes straight from FMA to FP8 conversion. Each warp asynchronously stages both K16 halves of the next K32 tile while consuming the current tile. An empty final group drains the last load. The projection grid, FP32 accumulation order, activation layout and on-disk weights are unchanged.

### SM121a disassembly

These counts cover the 32-row kernels from their K32 loop target through the back edge, inclusive. Old offsets were 0x0870–0x20a0 and new offsets were 0x0a10–0x1ce0. They describe the static code, including predicates. They do not measure cycles or memory transactions.

| Per loop or launch | Dense reference | HB5 direct | HB6 direct |
|---|---:|---:|---:|
| Instructions in loop | 388 | 302 | 302 |
| Byte permutations | 65 | 24 | 24 |
| Lane shuffles | 16 | 0 | 0 |
| Funnel shifts | 71 | 65 | 61 |
| Shared reads | 8 | 15 | 15 |
| FP8 tensor instructions | 8 | 8 | 8 |
| Registers per thread | 80 | 72 | 72 |
| Shared bytes per CTA | 5,120 / 5,248 | 7,040 | 7,552 |

All four compiled projections (two tile sizes and two weight widths) had zero spill loads or stores. The 64-row variants used 128 registers each.

The [driver fixture](../benchmarks/gpu_pipeline/deepseek_expert_check.cuh) now accepts matching or different tile sizes. Run `deepseek_prefill_pair reference.cubin candidate.cubin verify-packets` to compare like sizes across revisions. `verify-wide` retains the 32-to-64 comparison. The untimed GB10 run accounted for each of 774 picks exactly once across 30 jobs at width 32 and 18 at width 64. Gate/Up and Down matched byte for byte at both rank offsets, both widths and both tile sizes. Compute Sanitizer memcheck reported zero errors and zero leaked bytes.

### One uncached pass on .178 and .179

The trial used the same `dense` plan as dceb0bd45. Both ranks reported 368 prepacked matrices, 3,544,186,880 bytes and verified TP2 RoCE. The client used the same inputs and ordering. No profiler ran in the timed pass. Each answer matched the previous build, including the warmup excluded from the score. All requests stopped normally. The two timed responses each generated five tokens with three accepted proposals.

| Prompt | Client first text before → after | Server work before → after | Queue | Time from first text to close |
|---:|---:|---:|---:|---:|
| 4,859 | 2,430 → 2,308 ms | 2,354 → 2,234 ms | 0 ms | 154 ms |
| 9,500 | 4,631 → 4,381 ms | 4,441 → 4,191 ms | 0 ms | 130 ms |

Of the 372 ms saved to first text, 370 ms came from the server work intervals. The two tails took 284 ms combined, up from 235 ms. Eight remaining tokens cannot establish decode speed. Four of the other six long cases improved. The 637- and 3,579-token cases took 45 and 53 ms longer respectively. Median first text over 20 short cases went from 190 to 183 ms, mean from 211.30 to 192.25 ms and maximum from 380 to 284 ms. Eight short cases took longer. These lengths bypass the changed kernels.

The target allows 5,743.6 ms for 14,359 tokens. From 6,689 ms, another 14.13% must come out of the elapsed time. Even eliminating all 264 ms outside the server work intervals would leave 681.4 ms to save. The current evidence establishes the combined result. It cannot separate the effects of direct packet reads and asynchronous staging.

The native warning-denied check, 50 focused tests and OCI checks passed. The full native run passed 5,734 of 5,744 tests. All ten GLM failures matched the previous log after sorting. The file-length gates still flag seven MoonBit and three native files outside this change. The trial used temporary services and left the installed binaries unchanged.

The original eight-lane service passed its health check after the trial. Both ranks restored 135 of 135 KV entries.
