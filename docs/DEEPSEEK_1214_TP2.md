# DeepSeek 1214 distributed service

See the [deployment model card](DEEPSEEK_1214_MODEL_CARD.md) and
[mixed prefill deployment notes](DEEPSEEK_1214_VISION.md) for current image
support and the LFV1 protocol. The text benchmarks and setup below document
the earlier text-only service.

## Running the pair

Use the [LunaCake store, tokenizer, rank-specific Engram tables and private
service setup](DEEPSEEK_1214_SPARK.md) for the 1214 EXL3 checkpoint. Keep the
same authenticated loopback HTTP listener and SSH rank forward. The
management interface carries control traffic. Disk transfers use the
internal data interface. Layer payloads travel over the dedicated RoCE link.

Build the release native executable for the target. Export its CUDA source
with `lf-chat export service.cu` and build a matching image with
`nvcc -O3 -std=c++17 -arch=sm_121 --cubin service.cu -o service.cubin`.
Set `digest` to the verified SHA-256 of that image on both nodes. Use the
existing protected runtime token on the first node. Start the second node
before the first. The following device names and GID indices are specific
to the tested rail. Check the active port, GID type and peer subnet first.

~~~sh
# Second node
NCCL_IB_HCA=rocep1s0f0 NCCL_IB_GID_INDEX=3 \
  lf-chat serve-tp "$root" 1 127.0.0.1:18910 18911 "$PWD/service.cubin" "$digest"

# First node, with the private forward to the second node already established
NCCL_IB_HCA=rocep1s0f1 NCCL_IB_GID_INDEX=3 \
  lf-chat serve-tp "$root" 0 127.0.0.1:18910 18912 "$PWD/service.cubin" "$digest"
~~~

The binary resolves verbs and CUDA at runtime. The direct path uses the
existing HCA selection convention and does not require a system NCCL
installation. The two ranks exchange queue information only over the
private connection. On this link the maximum MTU was 4096 but both active
MTUs were 1024. Forcing 4096 led to transmit retries with no receives. The
queue pair uses the smaller active MTU. A captured startup check exercises
a 129,024-byte stripe and two consecutive 81,920-byte FP32 reductions and
compares every result before weight loading.

Keep the units supervised as a pair. A failed device step invalidates the
shared sequence and the process exits. Restart both ranks together. A
cancelled HTTP stream can release admission without resetting the pair.
For rollback, stop both ranks, restore the two saved pipeline units with
their own executable, cubin and digest, then start the follower and leader.
Do not mix protocols, images or versions between nodes.

## What actually runs

* Both devices traverse all 40 layers. Each rank reads its own twelve
  Engram heads per table. The graph joins the two halves on layers 1 and
  14. The host sends positions and token IDs, never an entire hidden state.
* Each rank handles 32 attention heads and four grouped output projections.
  The second output projection owns 4096 of 8192 input coordinates per
  rank. The reduction sums both FP32 contributions before the final Walsh
  transform, channel scaling, BF16 conversion and residual update.
* The six routed experts and shared expert use local output columns. The
  loader packs half of every EXL3 tile row. A split across half the file
  would change the input dimension. Each rank computes 1152 activation
  columns, exchanges them, computes 2560 output columns and joins them
  before the residual. These are disjoint gathers. Only the attention
  partials need addition. Two receive slots protect an unread reply when
  the remote GPU advances early. A full eight-row prompt divides each
  attention exchange into two messages to fit the registered buffers.
* For small batches, projection CTAs work on four or sixteen K ranges.
  They fold FP32 partials in a fixed order. Set `LUNAFLUX_TP_SPLIT_K=0`
  on **both** ranks to disable local K splitting for diagnosis. The
  follower skips the vocabulary head. The first rank evaluates it on
  every verification row or just the last row of a full prompt chunk.
* The copy-first drafter proposes up to five continuations from the
  current request's matching history. On a miss it uses a single target
  step. This version has no learned DSpark proposer. Only the exact greedy
  prefix plus one correction or bonus may enter the output queue. The
  next batch transmits the committed position so both Engram histories
  discard rejected rows. Visibility follows absolute positions. The
  136-slot local ring protects 128 live keys and the eight-slot compressor
  ring preserves a preceding even row across a rejected suffix.
* The chat response counts emitted completion tokens. The prediction
  breakdown counts accepted draft tokens separately. A verified correction,
  bonus or end marker never increases the draft acceptance count. The
  service records per-request steps and proposed and accepted totals.

## What was compared

On 2026-12-20, run the same 1214 text checkpoint on the same two GB10s
with a single RoCE rail, one request at a time. The control is
[TensorFold 83b5b7f](https://github.com/ashhart/TensorFold/tree/83b5b7f186570f74066f31454b43f499d54a8628)
with [Mia's 1214 patches](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/tree/0e04751f7cb69b62b1b5397820b3b281bea642be).
Compare the serving paths using the same chat messages, greedy sampling,
thinking disabled, six routed experts, the same output limits and a
540,672-token configured budget. A capacity setting alone does not
exercise a 512K prompt. Neither run includes the checkpoint load in TTFT.

Use a streaming HTTP client on the management host through a private
forward to rank zero. Start the clock before the request, mark the first
nonempty content and finish at the stream end. Tokenize the emitted text
again with the checkpoint tokenizer. For each set divide the sum of
visible tokens after the first token of each answer by the sum of the
corresponding decode times. This charges time spent rejecting candidates,
finishing a reply and closing the stream. Exclude uncommitted drafts,
internal padding and stop markers. End-to-end throughput includes prefill
and the first token. Report draft acceptance separately.

Run the first six ordinary requests and two copy-friendly controls together
four times. Keep the first sweep as warmup. Show each measured sweep and
the median, with the six-request subset separated. Also check three 196-token
continuations, twelve short answers against fixed references (trim and
case-fold), and a retrieval request. The latter checks a window beyond
the local attention ring. One retrieval is a diagnostic, not a latency
distribution. The short tests do not establish general model quality.

The intermediate TP build (executable `58526215`, CUDA `f9c939b6`)
gave 26.90, 26.81 and 26.61 visible decode tokens/s on the eight requests,
with all 32 answers byte-identical to pipeline. Its retrieval TTFT rose
from 20.04 to 23.62 s. Keep prefill regressions visible when comparing
the final build, which skips the unused remote head transform.

## TensorFold control notes

* `block_attn.zig` keeps the accepted compressor row alive. The equivalent
  LunaFlux state is indexed by absolute position. `block_moe.zig` separates
  disjoint Engram columns from reductions. In the native service these use
  different GPU kernels sharing the same verbs connection.
* `draft/dspark.zig` proposes candidates with a learned head.
  `forward.zig` carries an accepted length, bonus and next position.
  The native path reuses MoonBit's copy-first drafter and greedy verifier.
  It makes no model prediction beyond a matching history. A repeated
  prefix can help with a verbatim answer and offer little for a sequence
  of novel numbers.
* Use the pinned release's AOT assets for both ranks, TP2, one slot,
  no session reuse, DSpark width five plus copy, prefill rows 2048,
  FP8 dense prefill and no target expert pruning. The temporary private
  server used NCCL 2.31.2 for initialization, four maximum CTAs and
  channels, a 1 MiB buffer and 65,536 cached Engram records per layer.
  Keep the 2 GiB hard memory floor. A previous launch forecast only
  1.97 GiB available at the worst point. These settings were process-local.
* Leave `TF_DSV41_EXPERT_TOPP` unset. Even a value of one enables the
  pruning branch in `block_moe.zig`. Both ranks faulted inside
  `dsv41_rg::prune_pass` during the first graph replay with that setting.
  Repeating with L2 prefetch off and synchronizing clean KV updates
  reproduced it. Removing the option and restoring both performance
  settings allowed startup. GPU crash collection was off during timing.
* TensorFold included a stop token on each natural termination. Its
  acceptance counters can include this token as well. Keep each engine's
  counters for diagnosis and use the common retokenized output for rates.
  All eight prompt counts agree in every sweep. The welcome and sky
  answers differ in wording. Also report the six byte-identical cases
  (1, 2, 4, 5, 7, 8), distinct from the first-six subset.

## Matched results

[Inputs, output text, tokenizer identity, counters and per-request times](DEEPSEEK_1214_TP2.json)
are saved together. The eight-request set produces 199 visible tokens on
both LunaFlux builds and 195 on TensorFold. The identical subset produces
131 on each. Reported figures are medians of the three measured sweeps.

| Measure | LunaFlux pipeline | LunaFlux TP2 | TensorFold TP2 |
| --- | ---: | ---: | ---: |
| First six, decode tok/s | 12.47 | 24.76 | 72.90 |
| All eight, decode tok/s | 12.45 | 26.46 | 79.65 |
| Byte-identical subset, decode tok/s | 12.41 | 27.33 | 105.27 |
| All eight, including prefill, tok/s | 10.06 | 17.46 | 53.16 |
| All eight, elapsed seconds | 19.79 | 11.40 | 3.67 |
| Median first content, seconds | 0.467 | 0.417 | 0.155 |
| 196-token sequence, decode tok/s | 12.72 | 25.25 | 138.40 |
| 1,198-token retrieval, first content, seconds, one sample | 20.04 | 23.96 | 0.60 |
| Short exact answers | 12/12 | 12/12 | 12/12 |

| Measured sweep | Pipeline | TP2 | TensorFold |
| --- | ---: | ---: | ---: |
| Eight requests 1 | 12.50 | 26.46 | 79.63 |
| Eight requests 2 | 12.45 | 26.59 | 79.65 |
| Eight requests 3 | 12.45 | 26.40 | 79.95 |
| 196 tokens 1 | 11.73 | 20.33 | 137.77 |
| 196 tokens 2 | 12.75 | 25.25 | 138.46 |
| 196 tokens 3 | 12.72 | 25.57 | 138.40 |

Six additional consecutive runs of the fixed sequence on the deployed
engine measured 25.29, 25.43, 25.67, 25.43, 25.47 and 25.38 tok/s.
They matched the reference sequence and are recorded separately from
the three-way comparison.

The deployed binary `2c8ceef8` with CUDA image `93438f9c` matched the
pipeline's response bytes on all 32 chat requests. All three engines
emitted the same sequence up to its 196-token cap and retrieved 6724.
The first six ordinary cases had zero accepted LunaFlux drafts out of ten.
The other two contributed 11/25 and 25/30. The mixed-set speedup of 2.13x
includes both sharding and speculation.

### What accounts for the gap

On the mixed set, native TP2 needed 162 decode steps per sweep and
TensorFold needed 58. The median post-first-content times were 7.22 and
2.35 s. Dividing those times by server rounds gives 44.6 and 40.5 ms
per step respectively. These are client-observed averages, including
draft work and transport. The larger difference is the number of steps.
On the fixed 196-token sequence, the native engine made no proposals
and needed 195 more steps after the first token. TensorFold accepted
162 of 162 proposals and took 33 steps. Replacing the copy fallback
alone with a faster lookup cannot predict this continuation.

Prefill is a separate regression. For 1,198 tokens the native loop calls
the paired forward 155 times (149 groups of eight and six single rows).
TensorFold enables its own segmented prefill with a 2,048-row budget.
The next comparisons should isolate wider prefill and a learned proposer.
The 20 tok/s result covers warmed decode under the measured load.
It does not extend to every request, end-to-end short chat or 512K input.

### Checks

The 44 focused native tests passed across the NCCL binding, chat service,
1214 model and selected-expert CUDA source packages. The generated decode
package itself has no standalone tests. The full native run passed 5,683
of 5,693 tests. The ten failures in `tests/packed_moe_execution` have
identical failure lines to the previous logs. Existing expectations were
left intact. Host-side sanitizer probes cover the binding and executor.
The device checks here are startup data validation and live inference.
