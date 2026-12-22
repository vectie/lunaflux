# DeepSeek 1214 on two Sparks · packed prefill and decoder replay

[Raw client and server samples, artifact digests and failed attempts](DEEPSEEK_1214_REPLAY.json)

**One round on .178 and .179.** The combined route reached 865.94 effective cold input tokens/s, up 31.88% from 656.59. TensorFold reached 2,252.75 at the same lengths. The 3,000 target remains open. The production services were restored to their prior configuration. The new paths remain opt-in.

| Engine, dense FP8 enabled | First content at 4,859 | First content at 9,500 | Combined input tokens/s | Short correct | Long correct | Total |
|---|---:|---:|---:|---:|---:|---:|
| LunaFlux 0f2744112 · cone | 8.102 s | 13.767 s | 656.59 | 16/20 | 7/8 | 23/28 |
| LunaFlux · packed cone | 7.835 s | 13.385 s | 676.67 | 16/20 | 7/8 | 23/28 |
| LunaFlux · packed + 127-row replay | 5.655 s | 10.927 s | 865.94 | 16/20 | 7/8 | 23/28 |
| TensorFold · 127-row replay | 2.044 s | 4.330 s | 2,252.75 | 16/20 | 8/8 | 24/28 |

### Where the seconds went

- On the 9,500-token request, moving activation quantization outside the output tiles and using prepacked weights saved 0.382 s. Reducing decoder work then saved another 2.458 s. Combined throughput increased by 3.06% from packing and by another 27.97% from replay. These are conditional changes in one run. Matrix microbenchmark speedups alone would overstate the gain.
- Both servers reported zero queue time on both timed requests. On the long request the server logged 10.724 s of prefill work on LunaFlux and 4.329 s to first token on TensorFold. Those clocks have different boundaries. The gap measured from the same client was 6.597 s. The short request gap was 3.611 s. The two lengths imply an extra 2.986 s of latency growth across 4,641 additional tokens. The timing data does not identify a specific remaining kernel.
- At 9,500 tokens, the target permits 3.167 s. LunaFlux would have to remove another 7.760 s. The next measurement should split the encoder, compressor, 127-row decoder and final token on the same request, then separate attention, routed experts and communication inside the encoder. No evidence from this run requires separate prefill hosts.
- For the two timed prompts the client saw 112/130 ms after first content on the old route, 114/130 ms with packing, 113/118 ms with replay and 89/88 ms on TensorFold. All four returned the same two codes. LunaFlux reports five output tokens, TensorFold six. The four remaining visible tokens per reply imply roughly 33.1, 32.8, 34.6 and 45.2 tokens/s respectively, including stream termination. Such short replies cannot establish sustained decode throughput.
- Startup through the first-stage ready line took about 183, 183 and 182 seconds on the three LunaFlux trials, measured from rank zero's plan log. Packing consumes an extra 1.82 GiB per rank including scratch. Qualify this cost against the production KV pool before enabling it. The benchmark did not test eight concurrent lanes or 512K inputs.

### Quality and failed attempts

The 28 scored requests include the original twelve short questions, eight additional code, ordering and arithmetic questions, six cross-record problems and two timed lookup cases. Exact answers are trimmed, case-insensitive and require a normal stop. The 29 client input counts agreed with the server logs and across runs. None of the two candidate configurations changed a baseline answer, including the unscored warmup. The three LunaFlux runs missed Python summation (q12), slicing (q13), a bitwise AND (q15), ordering (q16) and a cross-record subtraction (q21). TensorFold solved the subtraction, 47 − 9 = 38, where LunaFlux gave 36. The sample establishes no observed regression relative to the old FP8 route. It cannot establish broad accuracy equivalence or numerical equivalence to full attention.

Two incomplete **isolated** replay attempts failed at q21. The first emitted stale text at q20 because codes 18 and 19 matched encoder indices. After restricting early stops to actual cone boundaries, q20 still reached its output limit. The final-strip replay flag was suppressing encoder compressors and dispatching the wrong attention shape before compaction. A 1,185-token request uses 512, 418 and 254 encoder rows, then a separate head. In that last strip the unrestricted local count plus 512 global keys could reach 766 for 640 entries. The corrected plan uses the normal encoder for all strips and checks that replay is only selected on 127 decoder rows. The CUDA source was identical across the fixes. The candidate host executable changed. Only one complete pass per configuration is scored. The unsuccessful responses are preserved in the raw file.

## What changed

The old `dot_mma_wide` converted the same transformed activations to E4M3 per output block and decoded each EXL3 weight packet again for the next 32 rows. The new `transform_e4` combines the existing 128-channel Walsh–Hadamard transform, the same intermediate FP16 rounding and the FP8 conversion. It writes one pair of MMA input registers per lane. All output tiles read those bytes. This keeps the previous LunaFlux FP8 arithmetic, including its unit activation scale.

After both ranks connect and load the authenticated weights, `prefill_pack_*` expands just their local attention matrices into the GPU's K32 fragment order. The 168 packed matrix tables per rank occupy 1,918,894,080 bytes plus a 32 MiB activation workspace for 2,048 rows. The unmodified EXL3 weights remain available for decode. The 128 × 128 `prefill_gemm` runs eight warps per block and accumulates in FP32. The SM121a compiler reports 134 registers, 8 KiB shared memory and no local spill loads or stores. Disassembly contains `QMMA.16832.F32.E4M3.E4M3`. No hardware counter measurement is used to attribute a fraction of the whole model's time to memory stalls.

The path covers Q-A, the local half of Q-B, KV, the four local WO-A slices and indexer Q-B. It leaves expert projections, WO-B reduction, the draft model, paired requests and small matrices on their previous paths. A packed matrix is selected only for at least 128 live rows. A 127-row replay itself therefore runs the ordinary narrow kernels.

### Bounded replay

The TensorFold source reviewed was `83b5b7f186570f74066f31454b43f499d54a8628`. Its `zig/src/families/deepseek_v41/kernels_ops.zig` prepares a rotated FP8 matrix with per-row scales. The CUDA implementation in `zig/kernels/cuda/exl3_block/pfdense.cuh` stages tiled operands. LunaFlux independently pre-expands weights and preserves its own FP8 rounding. The steady-state comparison excludes that one-time startup cost.

In TensorFold, `forward_types.zig`, `ced.zig`, `forward_prefill_finish.zig` and `block_prefill_attn.zig` distinguish the 127-row tail from the much longer exact causal cone. Given N prompt tokens, the new mode in LunaFlux does the following.

1. Run layers 0–19 and the layer-20 key/index compressor over positions 0 through N−2. Preserve the layer-19 residual and mixing coefficients.
2. Use the final encoder strip to move rows [N−128, N−1) to the front. The last strip has at least 254 rows, so the two regions cannot overlap. Keep token IDs and absolute positions. Limit the local attention window to the live replay rows. All earlier global keys stay available. Rebuild the draft rings from the final three decoder taps.
3. Execute the last prompt token at N−1 through the full stack. The 127 preceding local rows and that token now fill a complete window. All earlier ratio-two strips started on even positions.

This truncates local ancestors. Keep it opt-in. It applies to fresh, unpaired text prompts over 512 tokens with prompt caching off and no paged state. Cached requests, large paged turns, images and requests with a reusable prefix follow the ordinary path. Neither model service nor client needs a new public request field.

## Reproduction

Use both matched LFV8 ranks. Keep `LUNAFLUX_TP_SPLIT_K=1`, `LUNAFLUX_PARALLEL=1`, `LUNAFLUX_PREFILL_ROWS=2048`, `LUNAFLUX_PREFILL_HEADS=4` and `LUNAFLUX_PREFILL_FP8=1`. The baseline is the previous LFV7 trial from [the cone experiment](DEEPSEEK_1214_CONE.md). Enable `LUNAFLUX_PREFILL_PACK=1` for the candidate and additionally `LUNAFLUX_CED=replay` for the bounded run. TensorFold uses `TF_DSV41_PREFILL=replay`, `TF_DSV41_PF_DENSE_FP8=1` and disabled sessions. The model and Engram tables are the same 1214 release on the same pair. Host .178 is rank zero and .179 is rank one.

Use a 32,768-token context pool for both engines. Only the benchmark builds of LunaFlux use a 16,384 input cap plus the unchanged 16,384 output reservation. Keep the score and maxima strides at 540,672. No long-context production limits change. Submit [the client](../benchmarks/gpu_pipeline/cone_bench.mbtx) modes `quality`, `warm`, then `once` to the private loopback endpoint. Temperature zero, no thinking, no cached prompt, one request at a time. Wait for the first content event, excluding SSE headers, heartbeats and empty deltas. The two timed lengths are processed in that order once per configuration. Divide total input tokens by the sum of both first-content latencies. This includes tokenization, Engram and graph overhead. It excludes service startup. The 3,059-token warmup is excluded from both timing and the scored question set. Per-request vectors and its answer remain in the raw data.

## Separate kernel and memory checks

The probe uses the actual old and new CUDA modules with synthetic tensors. In `packed` mode it compares all live BF16 output words from the old transform plus projection with the fused quantizer plus packed GEMM. Initialization and weight expansion are outside the timed region. Each shape gets a correctness warmup and one timed pair. Inactive peer slices remain untouched. Reported times are single CUDA event intervals on .178.

| Rows | K | N | Planes | TP rank simulated | Half bits | Old ms | Packed ms |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 1280 | 32768 | 1 | 0 | 10 | 0.73184 | 0.47178 |
| 257 | 1280 | 32768 | 1 | 1 | 12 | 0.44621 | 0.32947 |
| 512 | 4096 | 1024 | 8 | 1 | 10 | 0.87722 | 0.37459 |
| 129 | 5120 | 1280 | 1 | 0 | 12 | 0.18218 | 0.06944 |
| 128 | 1280 | 4096 | 1 | 1 | 10 | 0.06134 | 0.02653 |
| 128 | 5120 | 512 | 1 | 0 | 10 | 0.16989 | 0.06944 |

Run the [driver probe](../benchmarks/gpu_pipeline/deepseek_prefill_pair.cu) with `baseline.cubin candidate.cubin 1 packed` and separately with `1 replay` under Compute Sanitizer memcheck with full leak checks. The latter checks 254- and 511-row strips, a wrap at position 1,024, copied coefficients and IDs, and the causal attention response with stale ring slots filled with a large distractor. Both modes reported zero errors and zero bytes leaked. This covers the specified kernels only. The generic five-pair BF16 trial tool has a different input and repetition contract.

## Validation

The native warning-denied check, generated interfaces, formatting and all 47 focused tests passed on the build host. No public interface changes. The full native run passed 5,731 of 5,741. The same ten GLM failures are in the previous aggregate log, matched by file and test line. The OCI gate passed. Repository-wide boundary checks still flag unrelated telemetry, benchmark, import and size expectations, and the installed ripgrep lacks PCRE2. The CUDA ABI gate flags the existing ordered_executor.c, ordered_executor_probe.c and resources.c length limits.

The timing runs used temporary user services on loopback, with one engine at a time. TensorFold reported rank-one StopRequested and its rank-zero fail-fast status 70 during deliberate shutdown after all responses. No TensorFold sample was interrupted.
