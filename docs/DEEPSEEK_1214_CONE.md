# DeepSeek 1214 on two Sparks · cold prefill

[Raw samples, flags and kernel checks](DEEPSEEK_1214_CONE.json)

The recommended path is a dependency-preserving decoder suffix, four-head attention and 32-member expert tiles. At an explicitly provisioned 2,048-row scratch width it improved effective cold input throughput from 378 to 651 tokens/s. The experimental dense FP8 path reached 657 tokens/s. Neither reached 3,000. The 9,500-token median fell from 25.374 to 13.885 seconds on the non-FP8 candidate.

All engines returned the expected short answers and retrieved both receipt codes in the long prompts. This is 15 distinct inputs per engine and 19 responses including repeats. Only the three long prompts exercise the prefill specializations. No output-quality regression was observed in this sample. General model parity remains unproven.

| Engine and setting | 4,859 TTFT (s) | 9,500 TTFT (s) | Effective input tokens/s | Correct |
|---|---:|---:|---:|---:|
| LunaFlux baseline | 12.632 | 25.374 | 377.77 | 19/19 |
| LunaFlux intermediate · single cut, 64-member wide tiles | 9.600 | 15.608 | 569.50 | 19/19 |
| LunaFlux layered cone · FP8 off | 8.163 | 13.885 | 650.97 | 19/19 |
| LunaFlux layered cone · FP8 on | 8.061 | 13.763 | 657.49 | 19/19 |
| TensorFold full · FP8 off | 4.363 | 8.583 | 1090.47 | 19/19 |
| TensorFold full · FP8 on | 4.149 | 8.140 | 1161.32 | 19/19 |
| TensorFold replay · FP8 on | 2.012 | 3.672 | 2492.74 | 19/19 |

For each length all engines received the same text. Relative to baseline, layered prefill gained 72.3% aggregate throughput. At 9,500 tokens the target allows 3.167 seconds to the first visible token. The regular candidate still needs to save 10.718 seconds.

For TensorFold the full-mode FP8 setting increased throughput by 6.5%. Holding FP8 on and comparing replay with full mode gives another 114.6% increase. Replay changes how many rows run through the decoder. These are conditional differences, with interactions between the settings. They do not establish the time of a particular CUDA kernel.

On LunaFlux, E4M3 changed aggregate throughput by 1.0%. The 512-row TP projection fixture took 0.66224 ms before conversion and 0.74518 ms with native FP8. Its relative L2 difference was 3.56% and cosine similarity was 0.99937. This synthetic fixture measures conversion plus the fused projection. The faster instruction format still incurs conversion work in every output tile. In TensorFold kernels_ops.zig the eligible dense path allocates an M × K byte activation and M row scales before the matrix launch. Here each output tile converts its own inputs. A follow-up should time row-wise packing and all its consumers together and keep the FP8 option off unless quality and throughput justify it.

In the separate 4,096-row scratch check with LunaCake, a 7,459-token cacheable request returned in 12.411 s to first content. Its repeat reused 7,168 tokens (96.1%) and returned in 1.008 s. Both answers were correct. This is one same-process replay with an ephemeral local prefix key. Cross-restart recovery was outside this test.

## Comparison design

Two GB10 Sparks (.178 and .179), TP2 over RoCE, the same DeepSeek V4.1 Flash 1214 EXL3 checkpoint and Engram tables, six routed experts with no top-p pruning. Each timed engine owned both GPUs exclusively. The two ranks ran the same build within each trial. Engine boots, memory checks and the warm-up are excluded.

The [loopback client](../benchmarks/gpu_pipeline/cone_bench.mbtx) sent the same OpenAI streaming requests to rank 0 on port 18916. Greedy, thinking off, one request at a time, total context pool 32,768, no reusable prompt prefix. Each engine reported identical input counts per request. The release pool holding 524,288 input plus 16,384 output was left alone. Both LunaFlux benchmark builds set INPUT_LIMIT to 16,384 with the original 16,384 output reservation, keeping the score and maxima strides at 540,672 as required by the CUDA ABI. TensorFold used both context and pool tokens set to 32,768. This comparison does not qualify the larger serving pool or multi-user latency.

Each start ran 12 short objective questions, a separate 3,059-token warm-up, then three pairs of 4,859 and 9,500 tokens in AB / BA / AB order. A pair asks for two receipt codes at one fifth and three quarters of the text. All six timed requests count, including first-shape capture. The prompts repeat between rounds. “Cold” means no prefix hit. GPU graphs, filesystem pages and Engram reads can already be warm. These are three rounds per engine within a process, with no confidence interval for independent boots.

TTFT spans local request submission through the first nonempty content event. Headers, role frames, heartbeats, reasoning and completion speed are excluded. Each length uses median TTFT. Aggregate effective input throughput divides 43,077 input tokens by the sum of six TTFTs. It includes parsing, transport and first-token generation. Engine timing fields have different boundaries. TensorFold counts one more generated token in these replies. Judge the final visible text and stop reason, not the generated-token counter. Exact answers on this small set cannot establish unrestricted quality or identical logits.

## What actually runs

- LFV7 carries the active depth, row count and lookahead between ranks. The prefix always produces the layer-20 global KV and index. For a layer numbered L from 20 to 39, an omitted strip ends at least (41 − L) × 127 positions before the next checkpoint or final input row. This retains the last 127 local inputs as well as their causal ancestors. The scheduler rounds up to full strips and groups depths by four. It preserves the decoder and DSpark tail. The extra work along the rounded boundary is deliberate.
- At 4,859 tokens the plan uses 132,920 backbone layer-rows against 194,360 for the full pass. At 9,500 it uses 226,400 against 380,000. These reductions of 31.6% and 40.4% are work counts. Layer-20 compression, sparse indexing, tokenization, RoCE and the head still cost time.
- Large encoder strips use a separate linear window with 128 positions of history and write the last 1,024 positions back to the ring. Sum transfers remain striped at the transport boundary. Attention shares KV loads across four adjacent heads. The MoE emitter scans member and job offsets in parallel over 384 experts and feeds 32-member matrix tiles, including for wide strips. Short or contended steps retain the small scheduling quantum. Paired residents keep their own windows.
- Dense E4M3 uses native K32 tensor operations with FP32 accumulation on sm_121a. Disassembly of mat_32_e4_hb10 shows QMMA.16832.F32.E4M3.E4M3. The path converts operands on the fly. EXL3 unpack, the final rotation, indexing, expert matrices, router and decoding keep their existing arithmetic. FP8 changes intermediate values and has its own KV recovery domain.
- Engram lookahead overlaps the submitted graph. For new cacheable prefixes, the previous aligned device range is staged on the host and written to a private LunaCake volume while the next graph runs. The last strip and side rings remain under the seal operation. No cache storage was enabled during the cold comparison.

## Isolated controls

| Kernel test on .178 | Old ms | Selected ms |
|---|---:|---:|
| Attention, 512 rows at position 4,096 | 4.73046 | 3.09248 |
| Attention, 512 rows at position 8,192 | 4.72781 | 3.13053 |
| Expert job preparation, 512 rows | 0.04170 | 0.00701 |
| Expert job preparation, 2,048 rows | 0.05264 | 0.01789 |
| Expert job preparation, 4,096 rows | 0.06573 | 0.03203 |
| Gate/Up, 512-row fixture | 1.92070 | 1.92288 |
| Down, 512-row fixture | 0.94790 | 0.94589 |

Seven alternating measurements per kernel, median CUDA event time. The [driver probe](../benchmarks/gpu_pipeline/deepseek_prefill_pair.cu) checks output bytes at the start and end, including exact job ordering, per-expert counts and unique membership. The 64-member kernel was rejected. In the separate mixed 1–64 occupancy fixture it took 2.910 vs 1.603 ms for Gate/Up and 1.292 vs 0.721 ms for Down. Group scheduling improved while the two matrix timings above were essentially unchanged. Compute Sanitizer memcheck with leak checks on the exact probe reported zero errors and zero leaked bytes. That probe covers the selected exact kernels. The extended probe adds a numerical comparison of the E4M3 projection, also with no reported memory errors or leaks. These checks do not cover an entire model or every serving configuration.

## Controls and reproducibility

LunaFlux baseline a1271eaee and the candidate both use the deployed TP2 split-K and DSpark paths. Baseline strips are 512 rows. Candidate runs use LUNAFLUX_CED=1, LUNAFLUX_PREFILL_ROWS=2048 and LUNAFLUX_PREFILL_HEADS=4 on both ranks. The default scratch provision stays at 512 rows for the serving configuration. Multi-rank changes require a matched binary and CUDA module. LUNAFLUX_CED=0 and LUNAFLUX_PREFILL_HEADS=2 select full layers and the previous head grouping. LUNAFLUX_PREFILL_FP8=1 enables experimental dense projections. Leave it unset for the exact path.

The control uses the staged TensorFold DeepSeek executables, not a GLM performance claim. The source snapshot reviewed is 83b5b7f186570f74066f31454b43f499d54a8628. In zig/src/families/deepseek_v41, serve_engine.zig requires rank zero for HTTP. Rank one runs tf-dsv41 follow with the model pack and assets. TensorFold reports 2,048 prefill rows. No expert top-p override was present. Both engines ran their native decoding stacks and split the model across both nodes. The same rank pair handles prefill and decoding. No external prefill workers participated.

In TensorFold's forward_prefill_finish.zig, replay builds encoder-only segments and finishes the decoder with ced.tailOf. The value keep in forward_types.zig is 127. The longer dependency formula in ced.suffixRows is a different operation. The fast replay control is useful for latency comparison, but the same answers on these examples cannot make replay numerically equivalent to full attention. In LunaFlux the earlier rows still supply the encoder and compressor. The default deliberately retains a longer causal suffix.

To reproduce, run the client modes `quality`, `warm` and `timed` in order after the service listens. Use `cache` only in a separate isolated LunaCake session with the same client process for both calls. The benchmark variant compiles the script body as a MoonBit native executable for the Spark. The CUDA driver probe uses both cubins, seven repetitions and the `quad` mode. Run it only while serving processes are stopped. Compiler checks and kernel timing are separate from HTTP measurements.

## Verification

The native warning-denied check, interface generation, formatting and the benchmark script check passed on the build host. The 43 focused tests include a backward walk over every suffix distance from zero to 2,667, both header lane extremes, all three strip widths and seals up to 524,288. The aggregate run passed 5,727 of 5,737 tests. The same ten GLM failures appear in the earlier full-run log. The repository-wide validation is not green. General boundary checks still flag benchmark and telemetry expectations, some scanners require PCRE2 support, and CUDA ABI validation rejects three pre-existing internal/cuda C files over its line budget. The OCI packaging validator passed.

Boot diagnostics excluded from timings include a scratch-width mismatch caught by the TP startup check and a control launch with the wrong follower executable. Both were corrected before measuring. On the isolated paging trial, use a private 0700 tmpfs directory for LUNACAKE_KV_RUNTIME and a separate private NVMe directory for LUNACAKE_KV_DIRECTORY. Test storage must not reuse the serving prefix directory.
