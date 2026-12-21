# DeepSeek 1214 mixed prefill

Keep the existing two-way LunaCake deployment, template-inclusive input limit
of 524288 and independent completion limit of 16384. Accept inline images in
user messages. The leader runs the checkpoint's own 32-block ViT and aligner
once per image. The peer receives the resulting BF16 rows on the private
control link. No external inference, image URLs, filesystem paths or JIT.

A visual span includes learned start, newline and end rows. Its mask selects
the VL router bias and breaks text n-grams. Segments may cross any number
of 512-row batches. The model's KV coordinates keep advancing across images.
Check visual answers on changed pixels under a fixed prompt, unchanged text
behavior, prompt boundary accounting and real long retrieval separately.

Reference algorithms from the DeepSeek MIT release
[ViT](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/main/inference/vision.py),
[grid](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/main/inference/image_processor.py)
and [fusion](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/main/inference/model.py).

## Runtime and budgets

Use the [model card](DEEPSEEK_1214_MODEL_CARD.md) for a runnable request.
The legacy pipeline remains text-only. TP2 advertises both modalities in
`/v1/models`. Only inline images on user turns are accepted. The RGB8 decoder
handles PNG and JPEG, plus still WebP via the system `libwebp.so.7` on Linux.
The transport budget includes Base64. No network fetch or extra model is
involved. A proxy can impose its own upload limit or stream lifetime.

For a grid of h by w patches of 14 × 14 pixels, charge
`ceil(h/3) * (ceil(w/3) + 1) + 2` positions. CUDA performs cubic resampling
and centering. Its edge pixels can differ from the upstream processor.
All 32 encoder blocks use BF16 projections with FP32 accumulation, two-axis
RoPE and full bidirectional attention. Each block computes one attention
row per CTA and head without allocating a quadratic score matrix. Pad
incomplete 3 × 3 neighborhoods with zeros before the two aligner projections.

Rank 0 loads 970,536,960 bytes of additional weights from the existing
LunaCake checkpoint. The dedicated vision scratch buffers total
277,872,668 bytes, reused between images. Both ranks reserve another
5 MiB for one dense batch of up to 512 visual and text rows. Each image
row sent to the peer costs 10,240 bytes. Text rows need no extra wire bytes.
The request body is limited to 8 MiB, decoded pixels to 16,777,216 in total,
image positions to 1,024 per image and 4,096 per request.

Row ID 129280 is private and outside the vocabulary. Both ranks consume the
packed payload in visual row order. Embedding selects the corresponding
5,120-element BF16 vector. Text resumes using the regular embedding table
and a fresh Engram history. The copy drafter sees only text following the
last image. The language model still attends to the full prompt.

## Build, rollout and rollback

Build the native service on the build host, using the target ABI for the
two GB10 executables. Export CUDA from the same source revision. The tested
target was Linux AArch64, CUDA 13.1, with an AOT image for SM 121a.

~~~sh
moon build --target native --release cmd/deepseek_service
lf-chat export v21.cu
nvcc -O3 -std=c++17 --cubin -arch=sm_121a v21.cu -o service-v21.cubin
sha256sum lf-chat-v21 v21.cu service-v21.cubin
~~~

The [machine-readable card](DEEPSEEK_1214_MODEL_CARD.json) pins the current
executable and cubin. The v21 executable for the measurements below used
`936bcc8f0542f80aef698942360795ecdc4473b8f35d967bbfe12f1f2d2f6d22`.
The function-calling upgrade reuses the same cubin. The exported source SHA-256 was
`5095df00488d15bad2d63822586b7b8d28c8751a14130c3e066d6d215e5df4b5`.
Retain the previous units, executable and image. LFV1 replaces LFT2 and
changes the embedding, Engram and router kernel signatures. Stop both ranks
before changing files. Start the follower before the leader using the
[existing TP2 setup](DEEPSEEK_1214_TP2.md) and the new digest. Check the
running executable on each node, query model metadata and send the example
request. For rollback restore the saved opt20 units on both nodes, including
their matching binaries and image hashes, then repeat that startup order.
No change to credentials or Engram artifacts is needed.

## Acceptance on two DGX Sparks

The old service returned 400 for inline PNG and WebP. The updated service
answered the blue example through the authenticated internal ingress.
The following are separate TP2 requests. Elapsed times are client wall
times including visual encoding. The server's generation clock starts
after encoding. Timings here are individual samples unless labeled otherwise.

| Input | Prompt tokens | Outcome | Seconds |
|---|---:|---|---:|
| Red / blue PNG, identical question | 204 each | Red / Blue | 0.978 / 0.945 |
| Red JPEG | 204 | Red | 0.933 |
| Two halves, swapped pixels | 222 each | Reversed left/right answers | 1.075 / 1.038 |
| Blue circle on white | 197 | Blue circle | 1.434 |
| Two images | 385 | Blue then red | 1.888 |
| 1678 × 937 WebP, 945 visual rows | 965 | Read “DeepSeek V4.1 Flash 1214” and “fits 2x DGX Sparks”, recognized whale | 14.925 |
| Early code + 4,800 weather lines + image | 33,831 | 468391, blue, circle | 108.813 |
| Red image + code + 9,400 weather lines + second image | 66,234 | 729164, red, circle, blue | 231.409 |
| PNG then long counting task | 241 | Blue then numbers, 16,384 output tokens, finish reason `length` | 225.401 |

For the two-image run, put the red PNG first, then "Verification code is
729164. Keep this number." followed by 9,400 lines of "The weather station
recorded clear skies." and "End of report." Append a blue circle on white.
Request the code, first color, second shape and its color in one line,
allowing 16,384 output tokens. The response used eight tokens. This is a
controlled retrieval test on repetitive text, not a dense document benchmark.

The last test measures stream length. It makes no claim about the
correctness of every number. The input-limit test uses `lf-chat count`
with a user turn containing 524,100 repetitions of ` a`, the example PNG
(184 positions) and four template positions. Both deployed builds admitted
524,288 input and 16,384 output together and rejected one extra token in
either budget. The follow-up [full run](#full-budget-run) used all 540,672 positions. The pair
serves a single sequence. A second request during generation received
503 and succeeded on retry.

The 49-request text replay used the same authenticated internal path,
with three measured sweeps and the same visible-output accounting.
This is a before/after comparison of the deployed engines. Some answer
lengths and wording changed, so it cannot establish exact logit parity.

| Text metric | opt20 | v21 |
|---|---:|---:|
| Objective answers | 12/12 | 12/12 |
| Median decode, visible tokens/s | 55.84 | 56.49 |
| Median end-to-end, visible tokens/s | 40.30 | 40.46 |
| Median decode step, ms | 55.24 | 56.11 |
| Median first content, ms | 170 | 177 |

The three v21 decode results were 57.08, 56.35 and 56.49 tokens/s.
End-to-end results were 40.78, 40.41 and 40.46 tokens/s. These rates
describe the text workload and cannot predict long visual prompt latency.

## Full budget run

Using one uninterrupted request over the private TP2 stream, the deployed
v21 pair returned HTTP 200, 524,288 prompt positions, 16,384 output tokens,
`finish_reason=length` and one `[DONE]`. No unit restarted. This run
exercised capacity with a deliberately repetitive workload. It does not
measure reasoning quality or retrieval accuracy on 512K of distinct facts.

- The prompt includes the chat template and 184 image positions. It used
  74,800 repetitions of a short weather sentence, a 428-token padding
  suffix, the blue example PNG and a color-and-count instruction. The
  serialized body was 3,218,135 bytes. The deployed tokenizer rejected
  one more padding token. The 1,024 batches of 512 covered the full prompt.
- The client measured 3,620.44 s until the first content delta, including
  upload, tokenization and encoding. The engine logged 3,617.049 s after
  preparation. There were 216 prefill comments. The first answer was
  `Blue`, followed by all integers 1 through 5,794 in order with no skips
  or duplicates. The cap stopped generation before 10,000 as intended.
- Wall time was 4,005.58 s. The effective prompt rate was 144.81 positions/s.
  After the first delta, 16,383 tokens took 385.14 s, or 42.54 tokens/s.
  Across the whole request, output throughput was 4.09 tokens/s. The
  engine logged 2,941 verification steps and accepted 13,442 of 14,541
  proposals. Proposals are never added to the returned token count.
- First content took 90.4% of the wall time. The cost grows within the
  prompt. Each of the early index refreshes (layers 2, 8 and 14) scores
  visible compressed history, and layer 20 scores the full visible range.
  Only later refreshes use the layer 20 block shortlist. Inspect
  `GPU::attention` and `index_score` before attributing a specific fraction
  of the delay to an individual kernel. The end-to-end timer alone cannot
  isolate that cost.

The nodes each report 121.69 GiB of usable system RAM shared with the GPU.
We sampled Linux `MemAvailable` and process status every 3 seconds, 1,336
times on each node. These are sampled minima, not allocator high-water
marks. The difference from baseline excludes weights and buffers already
resident in the warm service. Process RSS alone does not capture GPU usage.

| Rank | Before, GiB available | Minimum, GiB available | After, GiB available | Peak service RSS, GiB |
|---|---:|---:|---:|---:|
| 0 | 3.78 | 3.45 | 3.46 | 0.70 |
| 1 | 5.99 | 5.80 | 5.82 | 0.55 |

The service processes reported zero swap use in every sample. System swap
was already occupied on both hosts. It did not increase above the starting
values. See the [machine-readable record](DEEPSEEK_1214_MODEL_CARD.json)
for KiB samples and the request digest.

## Public gateway

The same existing enterprise credential was used on its original client
with certificate validation at the published HTTPS endpoint. Before the
update, the grant listed the model but omitted modalities and limits.
After deployment it advertised text and image inputs, a 524,288 input
limit and a 16,384 output limit. Unauthenticated requests returned 401.
Conflicting completion-limit parameters returned 400.

The two-image 402-position request returned “Red, Blue” as JSON in 2.037 s.
Reversing the two images returned “Blue, Red” over SSE in 1.724 s. With
`max_completion_tokens=1` the same request returned “Blue” and `length`.
A separate stream used 80,915 input positions with two images separated
by 11,500 lines of text. The public response lasted 290.488 s, including
18 prefill comments. The answer “715932, red, blue circle” matched the
identifier and both images. There were seven completion tokens and exactly
one `[DONE]`. The first HTTP byte arrived at 16.491 s. The engine logged
289.044 s until first content on its own clock. Those measurements are
different. The 540,672-position record above is for direct TP2.

## Reproduction checks

Run the focused checks on the build host, then use the actual serving
cubin on a compatible GPU. The standalone probe needs the CUDA driver
and development headers. It allocates no checkpoint.

~~~sh
moon test --target native --deny-warn cmd/deepseek_service media/rgb8 kernels/deepseek_v41_decode runtime/approved_fs
cc -std=gnu11 -I/usr/local/cuda/include tests/deepseek_1214_exl3_probe/vision_probe.c -ldl -o vision-probe
for tool in memcheck initcheck synccheck racecheck
do
  compute-sanitizer --tool "$tool" --error-exitcode 7 ./vision-probe service-v21.cubin
done
~~~

The focused suite passed 37/37. The full native suite passed 5,690/5,700.
The same ten GLM assertion failures reproduced on baseline `abfbf4ed`
in `integration/glm53_packed_expert_upload` and `tests/packed_moe_execution`.
The sorted failure lines matched. Host ASan and UBSan checks for WebP
covered valid data, truncation, pixel limits and recovery.

On rank 1 the serving cubin passed the mixed probe with zero memory
errors, leaks, uninitialized reads, synchronization errors or race hazards.
It exercises the 588-column tail, final partial tile, attention, channel
padding, image delimiters, interleaved embeddings and the choice of
text versus VL expert bias. The smaller encoder-only probe also passed
on rank 0. After long requests the rank 0 host had about 3.8 GiB available.
An additional CUDA process there intermittently failed to retain its own
context with CUDA error 2, before running a kernel. Run the standalone
probe on the follower or before loading the leader on a tight-memory pair.
Both live units remained active with zero restarts. The authenticated
example still returned Blue after the 66,234-token request.
