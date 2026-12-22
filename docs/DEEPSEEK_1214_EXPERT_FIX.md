# DeepSeek 1214 · TP2 prefill correctness

One new LunaFlux run on the two GB10 Sparks recovered all seven lost answers. Every response matched the last working revision, including its five errors. **1,389.63 input tokens/s falls short of 2,500.** [Client responses, server records, checks and artifact identities](DEEPSEEK_1214_EXPERT_FIX.json)

| LunaFlux build | 4,859 first content | 9,500 first content | Effective input tokens/s | Short | Long | Total |
|---|---:|---:|---:|---:|---:|---:|
| 035c29296 · archived | 4.100 s | 7.792 s | 1,207.45 | 16/20 | 7/8 | 23/28 |
| 4935b6c7e · archived | 3.549 s | 6.799 s | 1,387.61 | 16/20 | 0/8 | 16/28 |
| Repaired · measured | 3.612 s | 6.721 s | 1,389.63 | 16/20 | 7/8 | 23/28 |

The faulty build hit the output limit on every long case. The repaired build returned `6724,8159` on both timed prompts and stopped normally on all 29 requests. Relative to the faulty build, the shorter timed case took 63 ms longer to first text and the longer case gained 78 ms. A 0.15% change in their combined rate is inconclusive for one pass. The gain over the working archived build is 15.1%.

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

| Input tokens | Queued | Server prefill | Other time to first text | First text | Budget at 2,500 tokens/s |
|---:|---:|---:|---:|---:|---:|
| 4,859 | 0 ms | 3,534 ms | 78 ms | 3,612 ms | 1,944 ms |
| 9,500 | 0 ms | 6,517 ms | 204 ms | 6,721 ms | 3,800 ms |
| 14,359 combined | 0 ms | 10,051 ms | 282 ms | 10,333 ms | 5,744 ms |

Reaching 2,500 requires saving 4.589 s. Even eliminating all 282 ms outside server prefill would leave a 4.307 s gap. The larger prompt alone accounts for 2.921 s of the first-text shortfall. Further work needs a breakdown of encoder attention, expert projections, graph capture and device communication inside prefill. The one run does not establish which dominates.

## Validation

The warning-denied native check and all 48 focused tests passed. The full native suite passed 5,732 of 5,742 tests. The ten failure records matched the archived GLM packed-expert and recurrent-decoder failures verbatim after sorting.

OCI packaging passed. The repository boundary check failed on telemetry, evidence checks and other modules, and the host's ripgrep lacked PCRE2. The CUDA ABI gate reported the same three oversized C files as before. Neither log identified a changed DeepSeek file. These failures prevent a clean repository-wide validation.

No production rollout or additional reference-engine run was performed. Both original services recovered all 31 cached entries per rank.
