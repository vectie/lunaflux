# DeepSeek 1214 · TP2 prefill correctness

Saving the receive address once per transfer reached **1,973.20 input tokens/s** on two GB10 Sparks. That is 42.0% faster than the repaired expert baseline. The 2,500 target remains open. All 29 answers matched that baseline, including the same five errors. [Client responses, server records, checks and artifact identities](DEEPSEEK_1214_EXPERT_FIX.json)

| LunaFlux build | 4,859 first content | 9,500 first content | Effective input tokens/s | Short | Long | Total |
|---|---:|---:|---:|---:|---:|---:|
| 035c29296 · archived | 4.100 s | 7.792 s | 1,207.45 | 16/20 | 7/8 | 23/28 |
| 4935b6c7e · archived | 3.549 s | 6.799 s | 1,387.61 | 16/20 | 0/8 | 16/28 |
| 127a1a8ee · repaired experts | 3.612 s | 6.721 s | 1,389.63 | 16/20 | 7/8 | 23/28 |
| d3204b271 · fused reduction | 10.592 s | 20.478 s | 462.15 | 16/20 | 7/8 | 23/28 |
| 143feb315 · saved RX slot | 2.512 s | 4.765 s | 1,973.20 | 16/20 | 7/8 | 23/28 |
| 64-row expert trial | 2.525 s | 4.771 s | 1,968.06 | 16/20 | 7/8 | 23/28 |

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

Only the start/stop lifecycle was checked on the build host in this iteration. Neither of the timings above includes an active profiler. No hardware breakdown is claimed here.
