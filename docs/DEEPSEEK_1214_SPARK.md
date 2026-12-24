# DeepSeek V4.1 Flash 1214 on two GB10s

For distributed chat, see the [TP2 service and matched comparison](DEEPSEEK_1214_TP2.md).
The original text service uses native LunaFlux CUDA on two GB10s.
It reads LunaCake artifacts directly. The current public model name is
`deepseek-v4.1-flash-1214`. Initial qualification used `c0d86975`. The
service uses the native EXL3 packet decoder in `kernels/deepseek_v41_decode`
with FP16 checkpoint scales.
A build of the checkpoint export command alone cannot serve chat.

## Revisions and inputs

The input runtime revisions were LunaFlux `c0d86975` and LunaCake `ed72318`.
The ModelScope EXL3 source was
`Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw` at observed revision
`9726c9f7`. Its verified manifest lists 67 files and 212,951,265,817 bytes.
The two hosts require the same 41 safetensors shards. Their combined tensor
payload within one copy is 212,843,367,044 bytes.

The external table source was
`gpuworks/DeepSeek-V4.1-Flash-1214-engram-tensorfold-tp2` at `17ed7a6b`.
Send rank 0 to .178 and rank 1 to .179. Their table bytes are 101,378,319,776
and 101,379,729,008 respectively. Keep each rank's own manifest.
A previous DeepSeek release's map or table is not an input to this check.

LunaNexa published both source manifests. The model streams used SSH bound
to .175, with the main file read once and streamed to both workers.
The data path here is SSH followed by managed local LunaCake seed and verify.
There was no LCTP peer transmission. No serving traffic is routed to the
staging directory. No TensorFold server participates.

The [upstream deployment recipe](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/tree/b365836)
pins [TensorFold at 83b5b7f1](https://github.com/ashhart/TensorFold/tree/83b5b7f186570f74066f31454b43f499d54a8628).
Only its CPU asset builder produced the offline token map, using the downloaded
tokenizer and configuration. The two independent runs agreed on
`809eb0a93c59a539bfd4e0deb0fc1a50ee481247a6e89bcf6b56d4c2483283d1`.
Its 129,280 raw IDs yield 99,092 distinct keys. The 24 buckets per layer
split at 192,001,740 and 192,007,016. Each on-disk table starts with the
little-endian word 0x31344e4531565344, which spells `DSV1EN41`.
Device weight allocation excludes the packed files. Host page cache,
resident lookup pages and scratch space still consume unified memory.

## Reproduce the preflight

Build `cmd/deepseek_1214_prepare` in release native mode. Use absolute,
private directories and a verified immutable source. For a store, supply
the unmodified trusted source manifest separately. LunaCake must verify
the store before the offline check. Each check exits nonzero on error.

~~~sh
lf-prepare map "$manifest" "$weights" "$assets"
lf-prepare headers "$manifest" "$weights" "$assets" "$engram" "$rank"
lunacake seed "$assignment" "$store" "$weights"
lunacake verify "$assignment" "$store"
lf-prepare cake "$assignment" "$store" "$assets" "$engram" "$rank"
~~~

`map` checks both original document hashes, the token map geometry,
bucket coverage and token IDs. Passing an Engram directory and rank
also checks the table headers, ranges and file sizes. It hashes a one-token
prefix and a four-token prefix into 24 buckets per layer. Each rank reads
12 of those rows per prefix and layer directly from disk. It decodes the
256 E4M3 values and eight UE8M0 scales in each row to FP32. Compare the
reported row and value digests against the same rank at the source. This
is a lookup sample. Verify all files separately against the source manifest.

`headers` joins
the index against all headers, verifies matrix shapes and scale pairing,
and checks all routed and shared expert dimensions. `cake` opens the
digest-named files of the verified revision and checks each mul1 marker.
It is an offline snapshot check. Online serving still needs a live store
lease through the final read and its own admission and resource limits.

The original V4 command first looks up a top-level hidden size and selects
4096 or 7168 with an FP8 schema. The new 5120-wide profile has nested text
metadata, 40 layers, 384 routed experts and six active experts per token.
Its 192,457 index entries include 47,887 matrix groups.

| Bits per weight | Groups |
| ---: | ---: |
| 2.5 | 9,216 |
| 3 | 36,864 |
| 4 | 1,198 |
| 5 | 600 |
| 6 | 9 |

## Paired projection check

The probe in `tests/deepseek_1214_exl3_probe` uses actual token-zero
embedding bytes as a repeatable test vector. It reuses this vector across
the live rows. This is a projection test, not a captured hidden state
or a model quality benchmark. Its independent scalar implementation passed
16,896 circular bit windows and 128 codebook comparisons against the pinned
`zig/tests/fixtures/exl3_oracle.bin`. Generate the old three-bit cubin
from the original revision and the two new cubins with the new generator.
The probe command can be built against the original source for the baseline
by using the original integer-width signature.

~~~sh
probe oracle exl3_oracle.bin
probe export current.cu
probe export-half half.cu
nvcc -O3 -std=c++17 -arch=sm_121 --cubin current.cu -o current.cubin
nvcc -O3 -std=c++17 -arch=sm_121 --cubin half.cu -o half.cubin
probe pair "$weights" baseline.cubin current.cubin
probe half "$weights" baseline.cubin half.cubin
~~~

Both GB10s ran five trials in order 1, 2, 3, 4, 1 live rows. For three
bits the order alternated between old and new, with a warm launch then
16 synchronized launches per sample. The program checks inactive output
rows and rejects relative L2 error above 0.003 for the candidate.
The old kernel cannot safely read a 2.5-bit payload and is skipped there.

| Input | Prior relative L2 | New relative L2 |
| --- | ---: | ---: |
| Layer 0 expert 10 w1, three bits | 1.163461 | 0.001654 |
| Layer 21 expert 10 w1, 2.5 bits | unsupported | 0.001672 |

The old terminal kernel used the wrong tile order, bit-window direction,
codebook and rotations. Its lower time at four rows (6 ms versus 11–12 ms
for 16 calls) is not a valid speed baseline for a correct implementation.
One-row samples took 4–5 ms before and 3 ms after per 16 calls. Timing here
uses a millisecond wall clock and is unsuitable for a precise speedup claim.

The full API checker recorded ten CUDA_ERROR_NOT_FOUND returns for
`cuModuleGetGlobal_v2`, one per module load. The optional grid-stride hint
probe in `internal/cuda/modules.c` deliberately checks for that symbol.
The two diagnostic images do not declare a grid-stride contract. Retain
the API log. Separate memory-only runs with API reporting disabled found
zero memory errors and zero leaks on both hosts for both widths.

## Two-rank expert check

Read [the partition rules](https://github.com/ashhart/TensorFold/blob/83b5b7f186570f74066f31454b43f499d54a8628/zig/src/families/deepseek_v41/partition.zig)
in units of whole 128-element rotation blocks. For each 2304-wide expert,
each rank owns 1152 intermediate values. W1 and W3 select matching column
ranges in every tile row and slice SVH. W2 selects a contiguous range of
tile rows and slices SUH. Keep the opposite scale intact. The preflight
counts this packed payload for the main decoder at FP16 scale precision.
This excludes the other weights, runtime expansion, KV and workspaces.

~~~sh
probe export-tp2 gate.cu down.cu
nvcc -O3 -std=c++17 -arch=sm_121 --cubin gate.cu -o gate.cubin
nvcc -O3 -std=c++17 -arch=sm_121 --cubin down.cu -o down.cubin
# Run once on each respective host with its own rank and fresh output path.
probe rank "$rank" "$weights" gate.cubin down.cubin "rank$rank"
# Collect the two small output records for the offline comparison.
probe join "$weights" rank0 rank1
~~~

Both hosts used the first verified shard, token-zero embedding and layer
zero expert 10. The probe reads the full expert on each host and uploads
only the rank's slice. The host applies clipped SwiGLU to the two BF16
outputs. The join concatenates gate and up and adds partial down outputs.
The full scalar W2 reference receives the same rounded activation to isolate
projection error. This tests neither live NCCL nor token generation.

| Projection | Recombined values | Relative L2 against unsplit scalar |
| --- | ---: | ---: |
| W1 | 2,304 | 0.001654 |
| W3 | 2,304 | 0.001703 |
| W2 | 5,120 | 0.001633 |

Each output record matched its repeat under the memory-only sanitizer.
The five focused packages passed 43 tests. The native suite passed 5,674
of 5,684 tests. Both failing packages were independently built at
`c0d86975` and had the same ten failing tests and differences in GLM
upload and packed execution. No existing expectations were changed.

## Native pipeline baseline

The `serve` mode of `cmd/deepseek_service` uses a pipeline split. Stage 0 owns zero-based
layers 0–19, stage 1 owns 20–39 and the vocabulary projection. Both stages
read their twelve Engram heads and stage 1 returns its rows before stage 0
runs the token. The handoff carries four residual streams and mHC state.
The 20/20 boundary keeps compressed KV owners with their consumers. The
separate two-way expert test above exercises a different partition.

Build the native executable for the serving host and export the module
from the same checkout. CUDA compilation can run on a separate build host.

~~~sh
moon build cmd/deepseek_service --target native --release
lf-chat export service.cu
nvcc -O3 -std=c++17 -arch=sm_121 --cubin service.cu -o service.cubin
digest=$(sha256sum service.cubin | cut -d' ' -f1)
# Stage 1, with the second table partition
lf-chat serve "$root" 1 127.0.0.1:18910 18911 "$PWD/service.cubin" "$digest"
# Stage 0, with a private 127.0.0.1:18912 tunnel to stage 1 port 18911
lf-chat serve "$root" 0 127.0.0.1:18910 18912 "$PWD/service.cubin" "$digest"
~~~

Set `LUNAFLUX_RUNTIME_TOKEN` in the private stage 0 environment before
forwarding its listener. The gateway holds the same internal credential.
Client API keys stay at the gateway. The worker protocol must remain on a
private loopback tunnel. A listener health check alone does not exercise
the peer. Verify a complete chat and a second, streamed chat with history.
The decoder supports a single active text sequence, greedy sampling,
JSON and SSE. It has no image, tool, MTP or batch serving path.

Keep all tensors named `layers.*` in each verified shard. The keys for
Engram layers 1 and 14 reside in safetensors files 00001 and 00014,
alongside the preceding layer. Filtering by the primary layer silently
loses six tensors, even though the checkpoint is complete.

## Capacity and execution

The service accepts up to 524,288 **serialized prompt tokens**, including
BOS and chat delimiters, and up to 131,072 new tokens (default 32,768). The two budgets are
independent. The HTTP request limit is 8 MiB. Preflight the actual request
without loading weights or logging document text.

~~~sh
lf-chat count "$root" request.json
~~~

Use SSE for long jobs. The engine emits a comment every 15 seconds while
prefilling and flushes it to detect disconnections. Clients should ignore
comments. A proxy with a hard four-minute lifetime still cuts off a healthy
stream. Verify per-read timeouts, proxy buffering and the independent public
request body limit before advertising the private engine limits publicly.
Only one sequence can occupy the pair at a time.

The stage protocol changed. Upgrade or roll back both executables and their
matching cubins together. Preserve the old service files and private runtime
token. A vocabulary projection runs only for the last prompt row and each
generated step. The 8-row prompt path shares each dense matrix load over
four rows. Stage 1 queues the graph, serves the next chunk's Engram lookup
and fences before reusing activations. Decode still executes stages 0 and 1
in sequence. No tensor-parallel collective is active in this service.

* Cache each CUDA Graph by width, sparse path and whether logits are needed.
  Bind the gate, up and down offsets for 384 routed experts and the shared
  expert at load time. Keep all six selected experts and the shared expert.
  Matrix packets share reads across two output columns in original FMA order.
* Preserve the logical 128-token local window with 136 physical slots. A
  full chunk always starts at an even position. The 2:1 compressor consumes
  preceding even rows in the chunk. A singleton carries its unfinished pair.
* Layers 2, 8 and 14 each store 327,680 pairs on the first GPU. Layer 20 on
  the second GPU stores 655,360 rows. Each entry stores 512 BF16 features
  and 128 BF16 index coordinates. This costs 1,200 MiB and 800 MiB respectively,
  excluding local windows and scratch. Write the index before it is needed.
* Above 512 visible rows, rank only causally visible keys. Refresh the
  selection at layers 2, 8, 14, 20, 24, 28, 32 and 36. Above 16,384 rows,
  layer 20 retains 2,048 blocks of eight for later reindexing. A stable
  cutoff keeps earlier positions on ties. No cache truncation or CPU spill.

## Dual GB10 measurements, 2026-12-20

Use the same six SSE requests in order, greedy, one stream, from the
management host to the private runtime. Time first nonempty content and
the final usage event separately. Decode below is (generated tokens minus
one) divided by seconds after first content, including stop overhead.
Measure total time across all six requests. Each set consumed 107 prompt
and 142 output tokens. Graph creation is included on a cache miss.

| Stage | Total seconds | Median first content, seconds | Counting tok/s | Chinese explanation tok/s |
| --- | ---: | ---: | ---: | ---: |
| Original single-token path | 77.58 | 5.379 | 3.119 | 3.067 |
| Graph and chunking, run 1 | 16.94 | 0.711 | 11.087 | 10.951 |
| Graph and chunking, run 2 | 15.38 | 0.603 | 12.050 | 11.829 |
| Overlap and parallel reductions, run 1 | 15.27 | 0.543 | 11.700 | 11.656 |
| Overlap and parallel reductions, run 2 | 13.54 | 0.432 | 12.893 | 12.608 |
| Overlap and parallel reductions, run 3 | 13.47 | 0.437 | 12.994 | 12.665 |
| Final binary, run 1 | 15.19 | 0.552 | 11.818 | 11.613 |
| Final binary, run 2 | 13.53 | 0.437 | 12.913 | 12.684 |
| Final binary, run 3 | 13.51 | 0.432 | 12.978 | 12.632 |

The final binary `6fa64e90` used the same `a8e89cd0` image and added the
offline count and the SSE heartbeat. At 1,146 tokens the first comment
arrived after 15.083 s, content after 18.60 s. A 16,384-token budget was
accepted and the model stopped after two tokens.

All 48 comparisons matched the original text, prompt and completion counts
and finish reason. The counting prompt intentionally stops at the 64-token
cap. These are regression samples, not a general accuracy benchmark.

| Task | Prompt or turns in order | Output cap |
| --- | --- | ---: |
| Capital | 中国的首都是哪座城市？用一句话回答。 | 28 |
| Recall | 我叫小林，请记住我的名字。 → 好的，小林。 → 我叫什么名字？ | 18 |
| Invitation | 帮我写一句简短的中文欢迎语，给来参观未来科学城的小朋友。 | 72 |
| Count | 请从1数到50，用逗号分隔。 | 64 |
| Arithmetic | 9乘以7是多少？只回复数字。 | 12 |
| Explain | 请解释白天的天空为什么是蓝色的。请用两句话。 | 66 |

Retrieval used an initial 松果 marker, 185 or 683 repeated daily weather
records, then a request for the original two characters. Both returned
松果. At 1,146 input tokens, total time dropped from 31.52 to 18.74 seconds
with overlap. At 4,134 tokens it took 67.18 seconds. These lengths exercise
both compression thresholds. The second-stage block shortlist beyond
16,384 was exercised separately with synthetic data.

The real tokenizer admitted 524,284 repetitions of ` a` plus four chat
tokens and 16,384 reserved output positions. Increasing either budget by
one was rejected. Compute Sanitizer checks used actual CUDA kernels at the
final position, testing both compression ratios and both widths. Verified
KV writes, index scoring, block selection, reindex and attention, including
the final key. CPU sorts agreed on ascending, descending, equal and mixed
scores. Four EXL3 widths matched the previous GPU kernel byte for byte.
No memory errors or leaks were reported. This does **not** establish a
completed 512K prompt plus 16K generated answer. At even the short 4K
throughput the pair would be busy for hours, with additional scoring cost
at longer lengths.

## Short-context weight traffic

Read the safetensors headers of the forty deployed decoder shards. Sum
each active `.trellis` extent once. Exclude the MTP branch and the index
query projections inactive below 513 positions. For each layer sum the
three matrices of each expert and select six. Picking the six smallest
or the six largest gives the same total across this checkpoint.

| Component | Bytes per generated step |
| --- | ---: |
| Attention, including eight output slices | 3,165,388,800 |
| Six routed experts per layer | 3,078,881,280 |
| Shared experts | 884,736,000 |
| Vocabulary projection | 496,435,200 |
| Total | 7,625,441,280 |

This is a weight-volume estimate, not a hardware-counter reading. Scales,
router, Engram, cache, activations, repeated reads and cache hits affect
actual DRAM traffic. With one pass over these weights and no reuse across
tokens, 20 tokens/s implies 152.5 GB/s. 100 tokens/s implies 762.5 GB/s.
At [273 GB/s per Spark](https://www.nvidia.com/en-us/products/workstations/dgx-spark/)
the serial 20+20 stage model has a bandwidth-only estimate of 35.8 tokens/s
under those assumptions. Even perfect two-way overlap would give only
71.6 tokens/s before other costs. To cross 100, reuse the weights for
multiple accepted tokens per pass or measure multiple streams together.

## Comparing other performance numbers

[GLM 1104](https://github.com/MiaAI-Lab/GLM-5.3-Flash-DGX-Sparks-1104)
reports 47.8 tokens/s for one stream of prose and 87.3 aggregate at four.
[DeepSeek 1214](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks)
reports 66.2 and 129.6 respectively, with different sampling. Its greedy
bench reports 55.9 for one stream and 119.3 aggregate. These are upstream figures. The initial pipeline experiment ran alone.

The [architecture proposal](project/DEEPSEEK_V41_FLASH1214_100TOKS_ARCHITECTURE.md)
uses a different TP2 workload. The available v4 benchmark reuses two
300 MiB trellis allocations for 40 layers and zeros the router. It runs 80
real RoCE exchanges after graph synchronization. The v6 benchmark adds
fixed communication and router estimates, counts all LIVE rows and estimates
prefill from two dense projections. Neither harness checks accepted tokens
against an actual chat. Use those figures for kernel planning only.

The subsequent `serve-tp` experiment uses the actual chat path and reports
committed output, prompt latency and per-task results separately.
