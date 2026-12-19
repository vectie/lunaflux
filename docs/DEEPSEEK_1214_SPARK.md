# DeepSeek V4.1 Flash 1214 on two GB10s

The short-context text service uses native LunaFlux CUDA on two GB10s.
It reads LunaCake artifacts directly. The current public model name is
`deepseek-v4.1-flash-1214`. Initial qualification used `c0d86975`. The
service uses the EXL3 generator from `b4207206` with FP16 checkpoint scales.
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

## Native inference

`cmd/deepseek_service` uses a pipeline split. Stage 0 owns zero-based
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

## Limits and acceptance

The nested text profile advertises 1,048,576 positions. The initial service
admits **512 tokens including the prompt, template and answer**. This keeps
every eligible compressed position within index_topk=512. Lifting that
limit requires the actual sparse indexer, position-safe cache ownership,
chunked prefill, long-context retrieval tests and memory budgets on each
device. A 524,288-token prompt and 16,384-token completion need at least
540,672 positions plus template overhead. The checkpoint supports this
range. This build does not.

Short-text smoke results through the private gateway forward on both Sparks,
with the new kernel and a warmed model, 2026-12-20:

| Prompt | Tokens in / out | Time | Result |
| --- | ---: | ---: | --- |
| Capital of China | 15 / 5 | 6.37 s | 中国的首都是北京。 |
| Recall a name from conversation history, SSE | 24 / 4 | 8.89 s | 你叫小林。 and DONE |
| A short invitation | 21 / 16 | 11.80 s | 欢迎来到未来科学城，小小探索家们！未来等你来发现！ |
| Recall across the 128-token local window | 138 / 2 | 43.47 s | 松果 |

These timings include prefill. They measure the private inference path only.
A 68-token cap cut off a longer arithmetic explanation with a stray English
fragment. Do not infer general answer quality or long-context accuracy from
these smoke cases. The warm path currently spends about 0.32 s per token,
including each prompt token. The first performance priority is block prefill.
