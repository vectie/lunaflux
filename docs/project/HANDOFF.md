# LunaFlux Engineering Handoff

## Local inference · 2026-12-29

[Standalone adapter](../LOCAL_INFERENCE.md) is opt-in, outside managed
serving. Session-chat workers have no ready endpoint: a TCP connection
is not model readiness. Use fixed Content-Length for that HTTP parser.
Multipart rewriting must not decode the recording as UTF-8. On Apple
Silicon, verify the GGUF ID and audio modality after login before
admission; model processes and the listener may start in either order.
Do not promote a loopback fixture to physical CUDA acceptance.

Validation of 5f694c81f on .191: native check with warnings denied;
5,775/5,775 baseline and 5,779/5,779 after the addition. Optional MiniCPM
asset cases printed SKIP. A separate loopback run used the session_chat
fixture with real authentication, buffering and SSE and a test generator.
The M4 installation ran actual ASR, translation, image and text inference
through the local service. OCI packaging passed. Full release qualification
was not run to completion. Existing service, online, request, authority
and CUDA ABI static gates still fail on both source archives.

On this host, set CPATH for the extracted libibverbs-dev include directory
for NCCL (including separate release builds). Use a PCRE2-enabled ripgrep
and stable path ordering to compare static diagnostics: xargs splits the
CUDA vocabulary scan into batches. Keep alternate target directories under
_build or outside the module: generated format copies containing moon.pkg
were otherwise discovered as additional test packages.

## 2026-12-25 · opt45 selected after HB6-only Down test

[Paired results and reproducible patch](../DEEPSEEK_1214_HB6_DOWN_20261225.md).
Keep HB5/6/8 at depth 4. Depth 2 on HB6 cut registers from 64 to 60,
but 32 calls in a full step cost an extra 0.051 ms short and 0.034 ms
at 8K. Short communication and uncovered time masked this in the trace.
Use the uninstrumented client timings to choose between builds. The
[deployed tag and rollback hashes](../PRODUCTION_SOURCE.md) cover both ranks.

## 2026-12-25 · opt45 routed Down depth on .176

[One paired rotation per shape](../DEEPSEEK_1214_OPT45_20261225.md).
Changing the grouped helper globally also changes other call sites. The
offline patch selects depth 2 only for routed fused Down. Shared depth stays
at 4. HB6 saved 0.115 ms per 32 calls, HB5 cost 0.020 ms per eight calls,
and three draft calls saved less than 0.001 ms. These are synthetic weights
with serving call counts. Keep the default pending an HB6-only comparison.

## 2026-12-25 · opt45 paired GB10, shared-first experts

[Results and launch checks](../DEEPSEEK_1214_OPT45_20261225.md).
The same Gate/Up symbols now take a 9×8×40 grid. Use `lf-shared:` for
opt45 and `lf:` for the old 9×160×2 grid in the paired probe. At batch
one, unprofiled decode reached 125.57 tok/s short and 116.43 tok/s at 8K.
Gate/Up and mix improved. Both target and draft Down regressed slightly.
Keep the new grid fixed when isolating Down prefetch depth. Check gross
communication alongside uncovered time when comparing overlap.

## 2026-12-25 · opt41–43 paired GB10, shared-only prefetch

[Report and timing data](../DEEPSEEK_1214_OPT43_20261225.md).
Short decode rose from 120.19 to 122.89 tok/s with CUPTI off. At 8K,
profiled steps shortened by 1.439 ms but unprofiled throughput stayed
flat. Use the client measurement for throughput. Use `shared` in the F
window reader for `66eeeb325`. The 40 shared prefetches overlap selection
and transform almost entirely. Selection grew by 0.332 ms per short step.
Isolate the prefetch flag on the same binary before attributing that cost.
Keep the serving pair on its previous release.

## 2026-12-25 · opt40 paired GB10 and rotating MoE weights

[Timings, launch counts and checks](../DEEPSEEK_1214_OPT40_20261225.md).
The trace confirms 83 fewer pack and 80 fewer standalone collapse launches
per full step. Classify both scatter-collapse kernels as residual work.
Short residual time fell by 0.722 ms, while Gate/Up rose by 0.909 ms with
unchanged SASS. Isolate shared prefetch on the same binary before attributing
the change. The short attention kernel took an extra 0.247 ms. On .176,
shared4 differed in 44 HB6 outputs. Skipping empty Down tickets saved only
0.053 ms per 40 layers in the synthetic mix. No production promotion.

## 2026-12-24 · opt39 split F prefetch on paired GB10

[Stage timings and overlap](../DEEPSEEK_1214_OPT39_20261224.md).
The router matvec saved 0.478 ms per short step. The interval before
it grew 0.596 ms and the interval after it grew 0.235 ms. All 1,280
router prefetches overlapped both residual mixing and peer publication.
All shared prefetches overlapped expert selection. Compare the entire
projection-to-Down window before drawing conclusions from one kernel.
Use deepseek_f_windows.mbtx with split for these traces, on for a single
F prefetch and off when disabled. No production promotion.

## 2026-12-24 · opt38 paired GB10

[Stage timings and overlap](../DEEPSEEK_1214_OPT38_20261224.md).
The corrected F prefetch stayed inside all 16 TP slices. Moving it past
output projection removed all 1,280 overlaps per shape, but it now overlaps
every router matvec and nearly every select6_jobs. These two kernels account
for over 90% of the extra routing time. Compare the full projection-to-Down
interval when moving prefetch. Unprofiled short and 8K decode reached 119.83
and 110.83 tok/s, both within 1% of opt36. Original service restored.

## 2026-12-24 · opt37 F prefetch on paired GB10

[Timings and address accounting](../DEEPSEEK_1214_OPT37_20261224.md).
Keep the previous service. Without CUPTI, short decode fell from 120.27
to 117.66 tok/s. 8K stayed near 110. Gate/Up took less time in all 64
full steps, but the concurrent output projection slowed in all 64.
The F prefetch uses a 460,800-byte stride. Each TP rank stores 230,400
bytes per shared HB10 K slice. Eight of sixteen fetches per branch start
beyond that matrix, still inside the layer allocation. Check the final
chunk length as well as the stride. A clean allocation-level memcheck
and identical text do not establish correct prefetch coverage.

## 2026-12-24 · opt36 dual GB10 and matched expert counts

[Timings and diagnosis](../DEEPSEEK_1214_OPT36_20261224.md).
With CUPTI off, opt36 reached 120.27 and 109.80 tok/s for 26 and 8192
input tokens. Both diagnostic engines returned the same text. The TensorFold
client delivered its first text after 25 six-row targets had started. Discard
the resulting 509 tok/s estimate. Use the new cycles mode over the full
request and compare the first 31 six-row intervals on rank zero.
Matched group counts still leave 2.466 ms per 40 layers. Test the shared
expert F prefetch separately before assigning a cause. In the stock trace
486 µs per short step elapsed between sync return and the first Engram
copy call. That interval includes multiple host operations. The original
two serving processes were restored and checked. No runtime promoted.

## 2026-12-24 · opt34 Gate/Up and startup graph selection

[Paired measurements, 32 full steps and seven stages](../DEEPSEEK_1214_OPT34_20261224.md).
On the same GB10 pair, the opt34 Gate/Up stage took 1.364 ms longer per
verification step for short input and 1.643 ms longer for 8K. The N split
reduced shared storage, but increased time in 63 of 64 matched full steps.
Retain the opt33 kernel as the reference. Both uncached prompts used lane
1. The opt34 pre-capture targets lane 0 and both graph keys include the
lane. Measure the actual admission path before attributing TTFT to warmup.
The idle retry and staggered requests passed. No production upgrade.

## 2026-12-24 · opt33 FP8 KV accounting

[Paired decode and TensorFold trace breakdown](../DEEPSEEK_1214_OPT33_FP8_KV_20261224.md).
Count the extra FP8 row conversion in attention. Without it the short
stream undercounts the stage by 0.119 ms per step. On f9c47ed05, FP8
closed 0.157 of the 1.071 ms attention gap, leaving 0.915 ms after
rounding. The 8K attention stage saved 0.421 ms. Both streams had longer
gaps between GPU activities and lower throughput. Keep the default off.
TensorFold uses block-scaled E4M3 with a BF16 RoPE tail. LunaFlux retains
BF16 and writes a separate row-scaled view. Do not assume equal memory
use or precision from the FP8 label.

## 2026-12-24 · opt33 event-loop yield restored

[Staggered requests, timing windows and idle checks](../DEEPSEEK_1214_OPT33_YIELD_20261224.md).

With f9c47ed05, the four-token stream entered lane 2 while the first
request continued on lane 1. Its first content arrived after 384 ms
instead of 781 ms. The first request took 329 ms longer and both
requests finished 91 ms later overall. Keep the between-step yield for
interactivity. Admission should not depend on a second decoder already
being active.

The opt33 generated CUDA and device module were identical. Short and 8K
decode reached 109.49 and 104.28 tokens/s. Keep opt32 as the single-stream
reference. Capacity remained readable when the test peer was stopped.
Both health paths correctly reported 503.

## 2026-12-24 · opt33 compact-lane admission

[Paired timings, compiled instructions and staggered requests](../DEEPSEEK_1214_OPT33_20261224.md).

Keep opt32 as the performance baseline. opt33 reached 109.29 and 105.47
tokens/s for short and 8K inputs. Idle and disconnect recovery passed.
A second short request sent 402 ms after starting a non-streaming answer
waited 589 ms for admission and reused lane 1. The restored production
reference admitted the same request on lane 2 after 83 ms. The first
response took longer on the restored build, but the second request got
its first token before the first request finished.

Before adopting the single-lane yield change, isolate it with this test.
A new connection needs event-loop progress before ingress.pending is set.
Use a separate client and measure send-to-admit alongside time to first
content. Bulk throughput or an eight-lane capacity report cannot show this
interleaving failure.

## 2026-12-24 · opt32 paired GB10, idle recovery

[Performance and fault checks](../DEEPSEEK_1214_OPT32_20261224.md).

Short and 8K single-stream decode reached 114.90 and 106.16 tokens/s.
The 61.813 s compact-lane idle check passed with the same two workers.
After disconnecting on the eighth text chunk, the next request also passed.
Stopping only the experimental peer gave 503 tp_peer_down on both health
paths. Do not issue health probes during the idle interval. The new PING
can itself end a pending RoCE wait and mask a missing release. Check the
next inference first. Keep capacity probes separate and run them from the
runtime directory. A post-stop capacity query failed before send due to
the probe working directory.

## 2026-12-24 · opt31 idle failure on paired GB10

[Single-pass measurements and recovery evidence](../DEEPSEEK_1214_OPT30_OPT31_20261224.md).

Hold opt31. One four-token stream on compact lane 1 ended with a neural
verification and no subsequent work. Rank 1 stayed at 96% GPU utilization,
logged Xid 43 after about 12 seconds and exited with SIGABRT. Rank 0 still
reported 200 and no work at 62 seconds. The next inference failed with
RoCE completion status 12. opt30 passed the same check on unchanged
processes. Ensure the peer leaves the GPU wait before an unbounded idle
period. Test a real request after idle, including cancellation and slow
readers. A rank-zero status response alone misses this failure.

The 8K opt31 decode had two memcpy-to-embed gaps of 54.3 and 81.9 ms.
Trace host submissions at both boundaries before attributing the regression
to steady-state attention. The paired clocks differed by about 10.55 s.
Keep latency measurements within one clock domain.

## 2026-12-24 · opt31 architecture review, before paired testing

At `0a3aaf47a`, native checking, 73 focused tests and sm_121a compilation
passed. No paired run or deployment. Two cases need direct verification.

- After neural verification, rank 1 immediately calls verify_descriptor
  again. Compact lanes can finish without sending RELEASE. The GPU waits
  in exchange_pair with a 30 billion cycle trap. Check normal EOS,
  cancellation and a stalled reader followed by idle time and a new
  request on another lane. Hand the peer back to TCP before an unbounded
  wait. Both peers still use the LFV9 marker with capability word 2.
- Keep optional FP8 KV off while testing prefix restore and lane reuse.
  BF16 allocations remain. Eight paged lanes add 1,402,368,000 bytes per
  rank for FP8 windows and compressed rows. The pager registers only the
  original planes and sides. Verify a restored prefix against a cold
  request after switching lanes before enabling the FP8 read path.

## 2026-12-24 · opt29 on paired GB10

[Two decode windows, kernel counts and comparison with opt28](../DEEPSEEK_1214_OPT29_20261224.md).
Short and 8K streams reached 103.57 and 96.17 token/s. Gate/Up cost an
extra 3.678 and 4.084 ms/step with the same launch counts. Isolate the
three-stage load change before promoting it. The 8K request finished
earlier because its first token arrived sooner. The serialized input size,
lane selection and isolated KV setup differed across runs. The two
streamed outputs and the JSON control matched the reference.

Count down_fused_hb as both the Down operation and the end of its expert
window. Shorter tails still use combine_tp_shared. The new reader reproduces
five earlier windows from opt26 to opt28. Create the private tmpfs
directory before starting either rank. Both opt29 ranks reported zero
dropped CUPTI events and no checkpoint removal warnings.

## 2026-12-24 · opt27 and opt28 on paired GB10

[Cold short and 8K streams, seven stages and per-kernel counts](../DEEPSEEK_1214_OPT27_OPT28_20261224.md).
At 8K, opt28 reached 105.96 token/s versus 96.68 on opt27. Short streams
reached 110.23 versus 108.62. Both gave identical outputs on both streams and
the JSON control. Each input ran once. No release change.

Separate the 2.260 ms/step attention reduction at 8K from the 2.404 ms
reduction between verify_descriptor and the next memcpy. The latter spans
host staging. Instrument Engram reads and vary the run order before
attributing this interval to the attention change. A separate KV store does
not isolate the filesystem page cache.

Create both isolated directories before launch. In particular,
LUNACAKE_KV_RUNTIME must exist on tmpfs with mode 0700 and service-user
ownership. Omitting it caused a checkpoint removal warning on both ranks
before the first token of each 8K stream. These runs only cover cold KV.

## 2026-12-24 · opt26 on paired GB10

[Four single-run comparisons, per-stage data and the exact settings](../DEEPSEEK_1214_OPT26_20261224.md).
Default opt26 reached 110.63 token/s versus 110.34 for its parent. Reverting
only the 5-bit gate transform together with the router switch reached 109.95.
Disabling the two fusion flags on the stock binary reached 109.85. Retain
the default for development. A single short stream cannot establish a
production speedup. The active-work interval grew while the uncovered
interval shrank. Use matching cold starts and account for both.

The CUPTI reader must handle the new draft_pick_4 graph terminator and
reduce_decode_woa while counting the finish kernel only once. Both reader
modes agreed on all four runs. Replaying six prior traces reproduced the
previous seven-stage totals to their published precision.

## 2026-12-24 · Paired production source and integration checks

[Release checkout and binary verification](../PRODUCTION_SOURCE.md). The deployed
LFV9 source is 85781d4fbb. Keep later Markov, Split-KV and opt26 work on main.
An identical module alone cannot identify the host executable. Compare both
hashes, including the native objects and link order when reconstructing a build.

The GLM fused KDA path removed three intermediate convolution buffers and
three launches. A test executor still enqueued indices past the end of the
compiled plan. Iterate the emitted launches and check the expected counts,
workspace, under-budget rejection and generated expressions independently.

## 2026-12-24 · Upstream opt25 and deployed paired decoding

[Single-run measurements and caveats](../DEEPSEEK_1214_OPT25_20261224.md).
Measure the remote parent and actual paired build separately. Upstream
`b2f5d3057` uses LFV8 and 16K output. The deployed `a788c00e` has LFV9,
128K output and local kernel changes. The same profiled request reached
87.43 token/s on the parent, 87.03 on opt25 and 108.26 on the deployed
version. The draft selector saved 1.091 ms/step over the parent. The four
KV partitions plus merge cost 3.924 vs 1.876 ms across matching full
steps at positions 128–217. Recheck the crossover by effective KV length.
Recovered the paired service on both ranks and verified public JSON and SSE.

## 2026-12-24 · Paired decoding in service

Deployed `a788c00e` on both ranks with rollback to `133ed3e0`.
The [L + O run](../DEEPSEEK_1214_NOP_20261224.md) informed the production
build. Each rank packs an extra 500 MiB of Q-B weights at load. Both
ranks must speak LFV9. TCP selects the lane. Each neural draft requires
exactly one 32-byte RoCE verification descriptor within that step. Verify
the row count, lane, position and seed before using it. Leave copied
proposals and prefill on their existing path. Keep HTTP writes outside the
pair lock. Changing the protocol on just one rank breaks the step order.

On the 33-step case, 195 tokens after first text took 1,732.439 ms
(112.56 token/s). Public SSE reached eight active decoders. Cancelling one
stream left seven independent sequences intact. Its replacement produced
text after 600 ms and completed before any of the seven. Two requests
with one session ID had no overlapping output. A short answer and tool
call finished during a longer stream. A changed receipt code was retrieved
correctly with 4,096 of 4,357 input tokens reused. Quality exceptions
include a four-digit starting point misread before the other streams
arrived and incorrect arithmetic after a repetitive system filler on both
cold and cached input. No full-length claims. See the LunaNexa release
ledger at `docs/DEEPSEEK_1214_OUTPUT_20261224.md`.

Linux native strict check passed. Targeted tests passed 91/91. Full native
tests passed 5,763/5,773 with the same ten GLM packed upload and execution
failures as the baseline. All 15 edited source files matched the build host.

## 2026-12-24 · Packed expert reads, mHC projection and KV partitioning

[N–P one-shot ledger](../DEEPSEEK_1214_NOP_20261224.md) and
[timings from both ranks](../DEEPSEEK_1214_NOP_20261224.json).
Late fused mHC reached 51.339 ms/step, 115.10 token/s, 7.382 ms behind the
archived TensorFold run. Moving from two late kernels to one saved 2.014 ms
of kernel time and 1.479 ms elapsed per step. Of the fused kernel's 2.272 ms,
2.232 overlapped transport. TensorFold has 77 fused sites plus three separate
coefficient calls per full step. Count both paths before comparing.
Gate/Up unpack saved 0.014 ms, split KV including merge saved 0.598 ms.
Keep the experiments isolated. The three changes together lost 0.378 ms
against the four-way control. Original service restored on both ranks.
Native check and all 69 service tests passed. Full native suite passed
5,761/5,771. Removing N–P and restoring the six K–M files reproduced the
same ten assertion failures in the GLM packed upload and packed MoE suites.

## 2026-12-24 · Four K partitions, exchange overlap and smaller draft lists

[Implementation, stage ledger and restoration](../DEEPSEEK_1214_KLM_20261224.md).
On top of A–F, H and I, K saved 0.494 ms in Gate/Up but changed the
reduction tree and activation bits. L displaced arithmetic overlap and
cost 1.137 ms across transport and residuals. M kept 505 candidates per
rank per tail position and saved 0.103 ms in selection. M alone reached
112.43 tokens/s on this single synthetic task. The third verification
had five rows and the last had four. Identify a draft by the graph with
the last Markov pick. Row count alone misclassifies a five-row target.
All five previous ledgers reproduce byte for byte. Diagnostic only.
The original pair has been restored and the temporary units cleaned up.

## 2026-12-24 · Two-rank decode dispatch, Gate/Up and draft selection

[Measurements, source comparison and restoration](../DEEPSEEK_1214_TRI_20261224.md).
Five single-request configurations in one isolated load. A–F took 59.580 ms per step.
H + I + J on top took 52.454, still 8.496 above the archived TensorFold run.
H cut exposed target plus draft communication by 2.845 ms. The first publication
includes peer start skew. A single owner must hold the diagnostic channel until
the exit message. It lacks cancellation recovery and multi-lane arbitration.
I saved 0.402 ms in Gate/Up. TensorFold still splits K across four blocks.
J added 0.210 ms to selection because both ranks scored both halves. Keep it
out of the serving build. Uncovered rank-0 time accounts for 3.142 ms of the
7.126 ms combined improvement. Original pair restored and status verified.

## 2026-12-24 · Four follow-up decode experiments

[Code, timing ledger and restoration](../DEEPSEEK_1214_FOUR_20261224.md).
The four changes together saved 3.011 ms/step against ABC in the same process.
Deferred mixing saved 2.083 ms of exposed residual time. Sparse tail proposals
alter confidence even when the target accepts every draft. The fused sender
increased pack-through-add time on both ranks. Do not promote that candidate
on a faster total alone. The original 8-lane 512K service was restored.

## 2026-12-24 · DeepSeek 1214 three isolated changes and their combination

[Same-task measurements, patches, per-rank checks and rollback](../DEEPSEEK_1214_ABC_20261224.md).
One request per mode, original service restored. The combination went from
62.447 to 57.095 ms/step. The prior TensorFold run was 43.958 ms/step.
Avoid summing independent wall-clock deltas. Over 99% of prefetch time overlapped
other kernels, yet attention and residual mixing grew by 1.710 ms/step in the
combined run. Q-B improved, but the other modified projection multiplications
regressed in isolation. Keep the diagnostic switch and extra 500 MiB/rank out
of a release. The benchmark patch is for an isolated build only.

## 2026-12-24 · Decode source and GPU instruction audit

[Matched six-row layers and the three candidate changes](../DEEPSEEK_1214_MAJOR_FACTORS_20261224.md).
The first comparison to make is routed Gate/Up alone against the entire other
engine's Gate/Up. Even without the shared branch and merge, rank 0 trails
by 1.971 ms per six-row step. TensorFold also starts side-stream weight reads
before dense consumers. Most of their duration overlaps other work. Do not
report raw prefetch duration as potential savings or logical partial writes
as DRAM traffic. Inspect the full producer-to-consumer interval.
The analysis on the builder used archived traces and modules only.

## 2026-12-24 · Single-request paired GPU and host probes

[New measurements for all 21 hypotheses](../DEEPSEEK_1214_NEW_PROBES_20261224.md)
and [per-rank aggregates](../DEEPSEEK_1214_NEW_PROBES_20261224.json).
One isolated request accepted 162/162 proposals in 33 steps. No CUPTI drops.
Delaying the follower moved the first publish by 0.760 ms in draft and
0.766 ms in verification. Keep rank timestamps local and compare by position.
For six-row Gate/Up the last, warmer original was 0.854/0.750 ms slower
than the shadow across 40 layers. Q-B's difference shrank to 0.252/0.285 ms
against that same comparison. Never charge online repacking as a free operation.
Probe outputs were discarded. Validate candidate arithmetic before replacing
any kernel. Both ranks restored their original services (8 lanes, 512K).
The temporary patch injects delays and additional wire traffic, for isolated use only.

## 2026-12-24 · Seven stages of the paired decode trace

[21 hypotheses and falsification tests](../DEEPSEEK_1214_SEVEN_STAGES_20261224.md)
and [per-rank breakdown](../DEEPSEEK_1214_SEVEN_STAGES_20261224.json) reuse the one-shot traces.
On rank 0 the first target publisher took 1.190 ms per step on LunaFlux
and 0.033 ms on TensorFold. The other 79 combined were 0.452 ms faster
on LunaFlux. Measure both arrivals before attributing this to bandwidth.
The 1.193 ms of overlapping TensorFold mHC and RoCE activity is already
counted once. Avoid adding it to the exclusive totals.

## 2026-12-24 · One identical request on both engines

[Step accounting](../DEEPSEEK_1214_STEP_ACCOUNT_20261224.md) and [numeric record](../DEEPSEEK_1214_STEP_ACCOUNT_20261224.json).
Use exclusive GPU activity intervals for the client window. Adding the
TensorFold target prefetch durations yields 11.319 ms per step, of which
only 0.332 ms runs alone. Both engines accepted 162/162 in 33 steps.
The measured gap was 17.308 ms against an earlier 16.66 ms baseline.
Gate/Up and Down together contributed 4.587 ms, attention projections
4.586 ms and drafting 2.712 ms. Count both shared branches and their
epilogues against x3ld_epi. The 30.622 ms rank-zero expert interval
already contains surrounding work and overlaps the activity table.
No performance changes shipped. The original 133ed3e0 service is ready.
The standalone trace checks pass. The native suite repeats the same ten
GLM failures recorded before this measurement.

## 2026-12-24 · Controlled expert decode

[One-pass study](../DEEPSEEK_1214_MOE_20261224.md) and [measurements](../DEEPSEEK_1214_MOE_20261224.json).
The earlier 30.86 ms interval lacks an expert histogram. Do not treat a
synthetic 26-expert example as that request. At six rows 1.32 ms of the
1.60 ms matched projection gap to x3ld_epi came before Down. The warp-K
prototype reduced time in 17/18 cases but regressed at HB6 four rows.
Its grid needs six jobs per row even after folding the four split blocks
into a single CTA. Leave production untouched. One pair per shape gives
no confidence bound or qualification verdict.

## 2026-12-24 · TP2 timing, split cost and DSpark width

[Three paired studies](../DEEPSEEK_1214_THREE_HYPOTHESES_20261224.md)
and [numeric records](../DEEPSEEK_1214_THREE_HYPOTHESES_20261224.json).
The 80 FP32 publisher intervals span 4.01 ms on the repeat control.
About 1.35 ms follows the later arrival. Counting both ranks or adding
skew to inter-publisher compute double counts elapsed time. The 40
expert-side intervals total 30.86 ms. Four projection merges together
cost about 10 µs per layer. Split 8 and 4 have no median win and change
final bits. Real three-row drafting cut code step time but raised steps
from 245 to 279. Keep five. Fixed-position sampling misses the three-row
repeat entirely. Do not infer zero wait from a missing sample.
The diagnostic host and GPU ABI are paired and isolated in a benchmark
patch. Restore completed to 133ed3e0 with 276139a2 available for rollback.

## 2026-12-24 · Offline attention decode candidate

[Paired study](../DEEPSEEK_1214_DENSE_DECODE_20261224.md) and [numeric records](../DEEPSEEK_1214_DENSE_DECODE_20261224.json).
The current source emits four-group register prefetch for HB10 and HB8
attention decode. Host 3d6dca24 and cubin e8042913 are offline only.
Production remains 133ed3e0. Alternating modules after every projection
graph overstated savings. With 16 consecutive passes the two directions
saved 0.24 and 0.40 ms across 40 layers at six rows. Retain the FP32
fold and measure rank arrival skew before changing TP precision.

## 2026-12-24 · Dense 133ed3e0

The [TP2 decode comparison](../DEEPSEEK_1214_TENSORFOLD_DECODE_20261224.md) and
[timing vectors](../DEEPSEEK_1214_TENSORFOLD_DECODE_20261224.json) cover the register
prefetch and fused selection/grouping rollout. The 276139a2 pair remains the
rollback. Keep the vocabulary layout unchanged. The diagnostic lanes mode
requires a separately packed experimental module. Six-row expert overlap
changes the synthetic 40-layer savings from 11.52 to 1.39 ms. Measure
actual per-layer counts before extrapolating. Public code verification
saved 4.08 ms per step. For the 33-step 162/162 control, verification alone
still takes 53.97 ms against the historical TensorFold whole step of
42.89 ms. Measure rank skew separately from transfer and dense work.

## 2026-12-24 · Dense 276139a2

The [paired verification measurements](../DEEPSEEK_1214_DECODE_20261224.md)
cover both deployed ranks, the matched cubin and 70aac838 rollback.
Deploy host and cubin together. The tiled Markov head is packed in
16 KiB tiles during upload, never write this transient layout back to disk.
The idle trial runner must restore the query on each attention launch.
The synthetic disjoint expert test rejected both weight rearrangements.
No change to expert selection, KV layout or the 512K + 128K allocation.

Coding target verification consumed 91.85% of post-first-token service
time. Each wN field is calls / matching drafts / elapsed milliseconds,
including host work and peer waits. Short replies below eight steps do
not emit this diagnostic. In the 196-token control both engines accepted
every draft on the same number of steps. Timing differences remain even
at perfect acceptance. Separate the target path before tuning depth.

## 2026-12-24 · Dense 70aac838

Both ranks now run 70aac838 with 30b037ca as the rollback. GPU code and
weights are unchanged. An irreversible pretoken boundary makes the BPE
merge order in adjacent segments independent. Reset the scan to the first
surviving symbol of the current segment, never the start of the prompt.
Compared with the previous worker, token IDs matched byte for byte for
4,859 and 9,500 token retrieval, 14,404 token code and 15,364 token
multilingual fixtures. Retrieval encode medians fell from 79/206 to 1/3 ms.
The finite E4M3 table also cut a CPU row microbenchmark from 1.38 to
0.794 µs. The full native suite passed 5,756/5,766 with the identical ten
pre-existing GLM failures.

Cold TP2 prefill rose from 2,154 to 2,321 tokens/s. Mixed decode was
54.11 and public coding 46.82. On 36 disjoint experts, changing only
cp.async depth had inconsistent effects. Use the standalone CUDA driver
probe with two cubins and either `39 experts` or `73 verify-rows` to
compare output and median kernel times. Watch the memory cost of a second
CUDA context. With one member per expert, Gate/Up duration tracked weight
bytes across HB5/6/8. Measure actual distinct experts and progress per
verification before assuming the synthetic result holds for chat.

## 2026-12-24 · DeepSeek 1214 output window

Paired Dense 30b037ca accepts 524,288 input positions plus 131,072 output
positions and defaults to 32,768 output. Expanding host accounting alone
leaves sparse CUDA row strides inconsistent. Use one 655,360-position
constant for host and AOT code, and check the marker before weight loading.
The two GB10 devices passed the last-position CPU oracle and device
memory checks. A second CUDA context on the tighter rank ran out of memory
while the old model was resident. Run that gate during the drain window.
Keep the independent store and 666d9e49 manifest together for rollback.
The new 8-lane pair retained 32 GiB per-rank cache budgets. Six cold
requests measured 2,154 input tokens/s; mixed and coding rates were 54.05
and 47.41 output tokens/s respectively. The full native run had the same
ten GLM failures as before this change.

## 2026-12-23 · Capacity v1 and relay admission

Both ranks of the DeepSeek 1214 service now run the same capacity build.
The [contract](../INFERENCE_CAPACITY_V1.md) covers measured prefill rate,
outstanding rows, active decoders, logical KV positions and reservations,
and authenticated preflight with read-only checkpoint lookup. An immediate
admission never enters the legacy pending list. Legacy callers retain the
bounded gate. One session can hold one lane. Authentication and tenant
fairness remain outside this worker. The chunk scheduler can still
interrupt a cold turn for short work at a safe boundary.

A slot count alone did not control backlog. The partial rollout still
showed five occupied lanes awaiting input work. Once the relay owned the
queue, six cold prompts followed by two equal-sized prompts from another
key peaked at two occupied lanes and no sampled internal waiter. Eight
independent short conversations reached eight simultaneous decoders.
Streaming and ordinary disconnect tests both retired an 18,037-token
prompt before completion and allowed the next identified turn through.
Across two conversations under the same scope the second request reused
3,072 of 3,598 prompt positions. A different scope reused zero.

The paired restart preserved the cubin, weights and cache directory.
Leader recovery reported 115 of 115 checkpoints restored in 36.2 seconds.
Loading and recovery together took about four minutes. Preserve both
rank configurations on rollback. The previous binary remains available.

Native info, format and warning-denied check passed on the builder.
Service and lease tests passed 70/70. The complete engine run passed
5,808/5,818 with the same ten pre-existing GLM expectation failures.
No GLM fixture was changed.

## 2026-12-23 · Chat admission and interrupted tool turns

Reject invalid histories before admission. A fresh user instruction after
a complete batch of tool results belongs outside the closed result tags.
Continue checking each result ID and reject incomplete or duplicate sets.
A synthetic request using this sequence reproduced the old 400 at the
public entry. No history replay or prompt recording was needed.

Use the authenticated scope and opaque relay conversation hint as the
scheduling key. Each keyed conversation can hold one permit on this
worker. Waiting requests own no KV lane. Reserve a permit before waking
a waiter, release it on cancellation and keep unrelated sessions running.
The queue can retain one additional wave of decoded inputs in host memory.
This is a per-worker scheduling rule, not a distributed concurrency limit.
There is no per-client branch. A missing hint never groups unrelated calls.

On the eight-lane paged deployment, keep one slot available for interactive
inputs. One extra anonymous bulk request can wait before admission.
Report these waiters separately from requests already holding a lane.
Count `identified_sessions` only while holding a physical slot. The count
of `unidentified_lanes` must stay separate because those requests may
belong to any number of conversations. Neither count includes callers
waiting for admission. Do not log conversation IDs or raw cache keys.
The estimate includes their uncached upper bound before lookup. A final
user segment up to 2,048 tokens with at most 16,384 uncached tokens of total
work can interrupt a backlog at least twice its size. Charge the actual
bypassed work, repay it from FIFO progress and check elapsed time at chunk
boundaries. The per-step selection scans at most eight tickets. There is
no latency guarantee for a full worker or an unidentified caller.

The native focused set passed 70 tests, including a 202,163 versus 14,019
token replay, FIFO order, owner isolation, disconnects and multi-turn
admission. The full run on the builder retained the same ten GLM failures
as the baseline. Kernel source and cubin were unchanged. This candidate
has not been switched into production.

## 2026-12-23 · DeepSeek 1214 prefill fairness and cancellation

A long input used to lose its FIFO ticket every 30 seconds or 16,384 rows.
A burst of 24K cold prompts also counted as interactive. Keep the ticket
through rotation and reset only the pairing budget. Only up to 2,048
remaining rows qualify for priority. After eight chunks or eight seconds
of bypass work, the oldest lane gets a step. Measure work separately from
time spent waiting for other lanes.

For scoped cached requests with a user turn, seal the aligned prefix
before the user delimiter and the aligned prompt tail when they differ.
Do not advance the shared archive over a variable suffix. A fork writes the
common pages into the lane's private tail, so two seals can cost more I/O
and cache capacity. The existing lease budget and expiry still apply. Record
the boundary during encoding. Tool results also use 128803, and extending a
short user seal in place on tool return loses the next session's prefix.

One inference request owns its socket. Observe peer EOF after reading its
body, wake waiters and leave at a safe chunk or decode boundary. Interrupting
a paired forward pass can desynchronize the two ranks. SSE comments have a
three-second target and are independent of cancellation. Authenticated
loopback GET `/status` reports occupied and queued lanes, outstanding prefill
tokens and an approximate FIFO wait in milliseconds. A cold rate is null.
It excludes future arrivals, decoding and HTTP latency.

The two-rank 1214 service retained eight lanes, full cached attention,
paired prefill, 2,048-row strips and four heads with FP8 prefill. Leave
resident weight packing off under memory pressure. Validate with the same
real tool return. On 24,370 new tokens out of 29,490, work time fell from
73.497 to 23.195 seconds. Queue waits were 20 and 17 ms respectively.
This is about 1,051 new input tokens/s, not a decode benchmark. A fresh
session after a tool return reused 5,120 tokens. Two simultaneous 31.6K
requests, one queued and one computing, both released on client abort.

## 2026-12-23 · [Direct routed expert packets](../DEEPSEEK_1214_EXPERT_FIX.md#direct-routed-expert-packets)

- Rebuild the SM121a cubin on both ranks. Plan code 5 and the pack count remain unchanged. The grouped FP8 kernel now reads adjacent producer bits directly and stages a full K32 tile per warp. The last window needs a clamped third word even though the excess bits are unused. Commit an empty group for the final asynchronous wait.
- Use `verify-packets` for a like-size comparison across cubins. `verify-wide` changes the tile size as well. HB5 and HB6 matched byte for byte for both rank offsets and both tile sizes. One uncached `dense` pass measured 2,146.66 input tokens/s with the same 29 answers and stop reasons as dceb0bd45. The two server work intervals account for 370 of 372 ms saved. Another 945.4 ms is needed for 2,500.

## 2026-12-23 · [DeepSeek dense projections](../DEEPSEEK_1214_EXPERT_FIX.md#engram-and-branch-mixing)

- The fastest single pass is now `LUNAFLUX_PREFILL_PACK=dense` with FP8 and replay, 2,033.56 input tokens/s. Use peer code 5 on both ranks. Look for 368 startup packs and 3,544,186,880 bytes per rank. The extra 80 planes use 75 MiB. Keep decode weights available for the smaller shapes. The former 32-row `reduce` reference measured 1,973.20.
- `verify-dense` checks the mixing norm alongside its logits and checks both rank offsets for Engram. A partial last tile must zero unused inputs and preserve the adjacent output row and the other rank's channels. For a 128-row CTA keep the 25,600-channel physical stride.
- 29 answers and stops matched the reference in the only timed pass. The mean over 20 short cases rose even though the median changed by less than two milliseconds. Neither new projection executes on these cases. A single pass gives no estimate of run-to-run variance.

## 2026-12-23 · [DeepSeek prefill timeline](../DEEPSEEK_1214_EXPERT_FIX.md#query-reuse-in-tc32-attention)

- Keep the 32-row `reduce` path as reference. `resident` opts both ranks into the TC32 query-reuse trial with plan code 4. It scored 23/28 but reached only 1,861.90 input tokens/s. The new symbols require a matching cubin. The peer compares the full prefill plan before the first exchange.
- Profile the unscored warmup only. On both Sparks `nsys stop` finished the report and left the service live. The launcher may affect the first request after stopping. Use relative times within each trace. The machines' wall clocks differed by about nine seconds.
- On the 3,059-token trace, routed Gate/Up and Down used 498–516 ms per rank. TC32 including replay used 63 ms. Before treating a long publisher as slow RoCE, match its ordinal across both traces and check the previous GPU idle interval. At publication 121 the two waits differed by 18.11 ms following an 18.17 ms difference in host gaps.

## 2026-12-23 · [DeepSeek 64-row expert jobs](../DEEPSEEK_1214_EXPERT_FIX.md#weight-reuse-in-routed-experts)

- Keep `LUNAFLUX_PREFILL_PACK=reduce` as the speed reference. One `wide` pass scored 23/28 with the same answers, at 1,968.06 versus 1,973.20 input tokens/s. A smaller histogram grid alone does not establish a faster projection.
- Use seven bits for the member count when a full job holds 64. Verify both ranks and weight widths with `verify-wide`. Use the binary from the 32-row run as the reference. Its member list can differ in order, so compare coverage and final destinations.

## 2026-12-23 · [Exact prefill reductions](../DEEPSEEK_1214_EXPERT_FIX.md#packed-reductions-on-two-sparks)

- The 512-row metadata describes a full tile even when the final pack grid is shorter. For the opt-in fused path derive the published byte count from the live grid height. The 16 MiB RX allocation contains two alternating slots, so only 8 MiB belongs to one transfer.
- Mode 1 measured 1,389.63 input tokens/s. The first mode 2 (`LUNAFLUX_PREFILL_PACK=reduce`) fell to 462.15. Its two residual kernels read the volatile CPU doorbell once per channel. Capture the completed RX address once in the publisher, then read it from device memory. Check both scatter kernels for `LD.E.STRONG.SYS` in the SM121a disassembly. The revised mode 2 reached 1,973.20 with all 29 answers unchanged, one pass each.
- Match the service and cubin when deploying. The publisher now receives an eight-byte device allocation as a second argument and both scatter kernels use that address slot. The GPU fixture deliberately flips doorbell parity after the reference add to catch stale slot selection.

## 2026-12-23 · [DeepSeek 1214 expert prefill repair](../DEEPSEEK_1214_EXPERT_FIX.md)

- W2 trellises are split along K, while SU retains all 2,304 channels. Index Gate, Up and SU with the same rank offset. Keep SwiGLU clipping and BF16 rounding before the SU scale. A rank-zero fixture or identical scales on both halves masks the regression.
- Use the untimed `verify` mode with the pre-fusion and candidate cubins. Upgrade both ranks and their cubins together. The paired K32 activation layout requires the corresponding reader. A single 1,024-row replay strip has a depth code and no second-lane header.
- The repaired build reproduces the 28 scored answers of `035c29296`. The 2,500 input tokens/s goal remains open. Keep client first-content time and actual answers together.

## 2026-12-22 · [Packed prefill and 127-row replay](../DEEPSEEK_1214_REPLAY.md)

- LFV8 peers must agree on packed weights and replay. A mixed pair cannot interpret the new strip codes. Keep the original EXL3 weights for short steps. Provision the extra packed allocation on both ranks before enabling it.
- Codes 18 and 19 describe replay messages. Comparing them directly with a layer number stopped the encoder early, returned stale content and then failed the next request. Only real cone cuts at or above 20 can terminate the layer loop. Test two different long prompts consecutively.
- On the last strip apply replay masking only after layer 19. Applying it to the encoder skipped key writes, mixed 8-block and 64-block head dispatch, and could exceed the 640 attention entries. Exercise a partially filled final strip after at least one earlier strip.
- The layer-20 compressor needs only collapse, and the tail still needs the prior mixing coefficients. Running the whole branch here overwrites them. A replay row must see only its causal local predecessors inside the replay, while global keys retain absolute positions.
- Keep full-mode prefix seals, paged turns, images and paired lanes on their ordinary path. Use the benchmark client's `once` mode for one AB pair. Its `timed` mode intentionally still performs the legacy three rounds.

## 2026-12-22 · [DeepSeek 1214 cold prefill](../DEEPSEEK_1214_CONE.md)

- Upgrade the executable and cubin on both TP ranks together. LFV7 carries the active decoder depth. Size the RoCE startup test from the entire allocated row capacity. Filling a single 512-row stripe and checking a wider allocation produces a false expert-stripe mismatch.
- Compute the cone from the earliest seal. All rows still need layer-20 global keys. Preserve 127 additional rows for DSpark. A 2,048-row prompt strip and a 32-member expert tile control different kinds of work.
- On this TensorFold revision only rank zero uses `tensorfold-dsv41 serve`. Other ranks need `tf-dsv41 follow PACK ASSETS`. Launching serve twice can load both models before the follower exits with NotRankZero. Set both the context and the pool on both ranks.
- Compare the original EXL3 arithmetic separately from E4M3. Keep the 512-row serving allocation until a wider scratch budget is qualified at full concurrency. Distinguish cold input throughput from cache reuse and generated tokens.

## 2026-12-22 · Cold prefill and same-host service restarts

Heartbeat comments arrive throughout prefill. They are not output tokens.
Compare server first_ms with prepare_ms and wait_ms separately. Keep cold
replay cache_prompt=false on both versions. Use the same full input with
cache_prompt=true to measure recovery, including the final unsealed chunk.

Upgrade LFV5 ranks together. A restart can reuse only scoped grants from
matching model, kernel and layout generations on both ranks. The two local
domains differ by rank, so compare the common grant after removing the
rank-specific domain. A local application ticket remains process-local.
In long sparse prefill the physical key index and compact score index
diverge. Direct-only tests do not exercise that distinction.

## 2026-12-22 · Large request admission and closing tool calls

Each successful native socket read can yield to the GPU worker. An 8 KiB
read window made a 387,437-byte research request compete with dozens of
prefill steps before admission. Check `receive_ms`, `reads`, `prepare_ms`
and then prefill wait separately. Keep the 8 MiB body cap on actual bytes.
The relay can still split a large read into many small HTTP chunks.
Consume one positive timer tick after upload progress, then revert to
the normal zero-delay yield. A client which stops sending cannot hold
the device. Only yield between entire peer exchanges.

When the last message is a tool result and the client retains declarations
with `tool_choice: "none"`, reuse the original preamble. Close the tools
after the result and reject generated DSML. Never advance the retained
checkpoint through this temporary instruction. Check automatic, disabled
and automatic calls on the same history in that order.

The local gateway replay used a lookup result of 37. The disabled request
went from 0 cached rows and 5.34 s to 1,536 cached rows and 1.71 s.
All three calls returned 37 with no new invocation in both runs.
For admission, send a cold 12,840-token prompt and start a second cold
6,245-token request two seconds later. The second reached the server as
159,047 bytes over 79 reads. With the larger read window alone, receiving
it took 28,939 ms. Its end-to-end client time was 53.79 s. Time both
requests since queueing can move from admission to prefill.

With the progress-triggered yield (ARM binary digest prefix `91dc5ef72bc2`),
the second request took 2,472 ms to receive, then 3,769 ms in the prefill
queue and 15,604 ms doing prefill. Client time fell to 25.39 s. The first
request took 48.78 s instead of 33.06 s including 15.69 s waiting. The
pair completed in approximately 48.78 s instead of 55.79 s. Both answers
were 37 with no prefix hits. This is one paired replay, not a throughput
or reliability guarantee. A separate two-turn research session read a
changed value correctly after resume and restored 1,536 of 1,662 rows
on its final response.

## 2026-12-22 · Chat message boundaries and interactive prefill

Some clients send tool context, workspace context and a question as separate
user messages. Encode adjacent user parts in order within one turn, retaining
part validation. Never collapse a tool or assistant boundary. Test with a
complete tool exchange and an incomplete one. The old admission catch-all
made short malformed histories appear to exceed the context window.

An uncached first request used to wait for every older long prefill turn.
Use the actual remaining rows after restoration. At chunk boundaries, allow
shorter work up to two direct spans to interrupt. Keep the interrupted ticket
and charge all overtakes to one shared budget. After eight chunks or eight
seconds of measured work, give the oldest ticket a step. This is a scheduling
budget, not an end-to-end latency guarantee. Device steps, decode sharing,
admission and queued work are still observable. Check contention with a cold
client and verify that the long request also finishes.

### Deployment evidence · 2026-12-22 · China time

- Based the two ranks on KV24 revision `daf0c7b5e`. After traffic drained,
  replaced only the executable in the active KV24 drop-in at 18:32. Both
  ranks ran the same build `8e347f340225` without automatic restarts.
  Preserve the preceding KV24 binary and drop-in for rollback. Retention
  and the dedicated prefix scope were unchanged. Restarting loses warm KV.
- A cold 36,631-token SSE request completed correctly in 136.88 s. During
  that request a cold 2,508-token WorkBuddy prompt returned the correct
  answer first. Server prefill measured 7,204 ms of work and 3,756 ms of
  waiting. The client took 22.23 s. The earlier 176 s wait had a different
  concurrency level, so these measurements cannot establish a speed ratio.
- Two identical 1,814-token public requests gave 0 and 1,536 cached tokens,
  respectively, in 4.42 s and 0.85 s. A Kimi Code tool continuation reused
  19,968 of 20,531 tokens and reached first token in 2.22 s. Its cold
  20,427-token first turn took 63.48 s to first token, with only 3 ms wait.
  Evaluate cold prefill and queue delay independently.
- Adjacent user messages, ordered images and tool replies passed through
  the public API. WorkBuddy, DeepSeek Harness and Kimi Code completed real
  file reads without client-side rewriting. Native check and 43 focused
  tests passed. Full native run passed 5,720 of 5,730. The ten failures
  matched the earlier GLM packed expert transport and packed MoE capacity
  fixtures. No new failing cases were observed.

## Automatic prefix reuse · source change

Separate execution width from the retained KV budget. The TP leader charges
each rank's plane pages and recurrent rings against `LUNAFLUX_PREFIX_CACHE_MIB`.
Active tails and detached readers still need disk headroom. Keep the restored
archive pinned during eviction and append only under exclusive ownership.
Use the longest *complete* matching checkpoint within the trusted relay scope.
A matching token fragment does not reconstruct an earlier ring state.
See [paging and scope](../DEEPSEEK_1214_PAGING.md#private-reuse).

## 2026-12-22 · [Paired prefill and incremental leases](../DEEPSEEK_1214_INCREMENTAL.md)

- A ninth arrival can reuse lane zero after the first short hit. The wide lane must then run in the first half of the graph. A compact turn owner can take the second physical half without giving away its scheduler ticket. Check both paired and borrowed counts in real traffic.
- On a hit, appending only dirty pages loses suffix pages that spilled during a turn switch. Commit the complete range after the saved split at a full-block boundary. Confirm directory membership as well as the reference count before updating an archive. Two references can also be two readers of an evicted snapshot.
- A successful follow-up can still reuse only the original seed. Check the cached row count on a subsequent request with additional tool evidence. Compare client output digests, verify the exact admission count and exclude interleaved public work. Keep the initial five seed costs separate from warm throughput.

## 2026-12-22 · [Cached follow-up scheduling](../DEEPSEEK_1214_TURNS.md)

- A restored prefix does not by itself skip a multi-block FIFO queue. Rank the actual remaining positions only after the validated two-rank restore. Charge bypass work across arrivals. Preserve the interrupted ticket, turn time and row credit. A borrowed chunk also changes the queued remaining length.
- Measure first usable events separately from first generated tokens. Tool deltas wait for complete parsing. Preserve the ninth request's client-side wait in burst completion statistics when testing an eight-slot service. Empty MoonGate connections do not prove the worker has drained.
- In a full burst, publishing the terminal SSE marker before the asynchronous peer release caused immediate slot reuse to fail with 503. Send completion outside the scope owning the slot and both KV views. Test by immediately submitting the next request, with no retry or artificial delay.

## 2026-12-21 · [TP2 prefill work sharing](../DEEPSEEK_1214_BATCH.md)

- Compare the end of the last response as well as the first, median and last text. A larger matrix can delay the first stream. Require zero reused positions for cold comparisons and replay each independent saved prefix.
- Both LFV4 peers must agree on packing. Run the startup wire probe over the full configured row count. A 512-row write followed by a full allocation comparison falsely rejected the 1,024-row transport on v26b. Startup has no second slot.
- Preserve separate compact KV planes, window state and history on both peers. Archive planes are grouped by type, while compact lane buffers are allocated by layer. Recompute the cursor after acquiring a turn. Test rank offsets against canaries as well as comparing active heads.

## 2026-12-21 · [TP2 first text and public reuse](../DEEPSEEK_1214_PREFILL.md)

- Split prefill work from waiting and time the first nonempty content frame. Comments are transport heartbeats. The private leader schedules eight histories over one TP2 executor. A full graph per chunk per lane postpones all first text when prompts are similar in size.
- Time-slice prefill and decode by service cost. A single verifier pass per 512-row chunk stalled streams even after first text improved. Never hold the device lock while waiting for another lane to drain. Include the direct-index threshold in captured graph identity.
- Verify the public grant via model discovery, JSON save and reuse, SSE suffix edits and a mismatched prefix. Retain only counters, never cache handles. Keep the controller credential checks even on a hit.

## 2026-12-21 · [DeepSeek 1214 NVMe paging](../DEEPSEEK_1214_PAGING.md)

- v24 requires matching LFV3 peers. Upgrade or revert both, including the user service drop-ins. In this deployment the previous drop-in is kept as `kv-v24/v23.conf` under the model directory. The original v22b base unit is still available. Do not mix versions.
- Keep all ring, MTP and compressor carry state private. Separate physical slots for small requests prevent writes to the tail shared by wide requests. A captured graph key includes both layout and page-fault mode. Dirty speculative rows require partial-page restoration before the next append.
- Compare direct cold, direct hit and independent requests separately. Do not copy cache capabilities to logs or monitoring. Reuse expires on restart. Anonymous NVMe objects are owned by LunaCake, activation and numerical checks by LunaFlux.
- Use a separate output directory outside the module when forcing a fresh format pass. A nested directory containing generated moon.pkg files can be picked up as duplicate packages by a full native test.

## 2026-12-21 · [DeepSeek 1214 concurrent sequences](../DEEPSEEK_1214_MODEL_CARD.md)

- Set `LUNAFLUX_PARALLEL=8` on **both** TP ranks for v23. Default 1. The LFV2 peer handshake checks the same width. Upgrade or roll back the two ranks together. Keep the v21 cubin. The deployment uses a user systemd drop-in named `80-eight-lanes.conf` over the v22b base units. Move the drop-ins outside the unit directories, reload user systemd and restart both ranks to roll back.
- Never remove admission checks just to accept more requests. Captured target and draft graphs bind device addresses. Include the slot in graph keys, keep peer history per slot, and only hand off the link between complete steps. In shared mode the tail of cache20 backs additional rings and carry. Long input plus reserved output must take slot zero exclusively, even if slot zero is currently free.
- Verify simultaneous progress using distinct prompts, eight active slots, independent SSE completions and serial answer parity. An HTTP 200 alone can be a buffered stream. Shared capacity is per sequence, including the requested output budget.

## 2026-12-21 · [DeepSeek 1214 function calls](../DEEPSEEK_1214_MODEL_CARD.md)

- A request may end on a complete set of tool results. Match IDs against the preceding assistant message and encode results in invocation order. An assistant call may omit content or set it to null.
- Preserve the checkpoint's DSML token when decoding a tool turn. Validate the complete block before returning indexed deltas. A partial argument must never trigger execution. The client owns execution and authorization.
- Count the schema, forced assistant prefix, history and image slots with the same encoder used by generation. The v22b budget check is separate from the v21 full-generation measurement.

## 2026-12-21 · [Full mixed prompt and output](../DEEPSEEK_1214_VISION.md#full-budget-run)

- Count first content separately from HTTP headers and SSE comments. The 524,288 + 16,384 run sent 216 prefill comments before returning Blue. Client TTFT includes work before the engine starts its clock. Use the actual usage trailer, finish reason and final event to verify completion.
- On GB10, process RSS misses device allocations. Measure system MemAvailable on both warm ranks and keep the peak load separate from incremental request growth. Neither rank restarted, but the leader had as little as 3.45 GiB available.

## 2026-12-21 · [DeepSeek 1214 TP2 vision](../DEEPSEEK_1214_VISION.md)

- Upgrade the TP2 peers and their cubins together. LFV1 carries packed BF16 image rows beside step descriptors. Count learned delimiters and every row break in the prompt budget, including across prefill chunk boundaries.
- Keep the internal visual sentinel out of vocabulary, Engram lookups and speculative copies. Advance KV positions for every visual row. Image rows need the checkpoint's VL routing bias.
- The server clock starts after visual encoding. Measure image latency at the client. Full-budget tokenizer admission, long retrieval and generating the output limit are separate checks.

## 2026-12-21 · [DeepSeek 1214 opt12 verified generation](../DEEPSEEK_1214_OPT12.md)

- The 1214 capture boundary at 37 is independent of the attention boundary at 40. Layers 37–39 still attend to compressed keys. Check the checkpoint's full 43-entry ratio vector. The paired carry ring must cover 16 pairs in a 32-row launch.
- Keep the six target experts, FP32 routing scores, and the same arithmetic at verification widths 1–6. Compare argmax on identical prefixes, then run the generated code against independent examples. Serial and speculative paths can agree on an invalid answer.
- Deploy the service and exported CUDA image together on both ranks. The grouped expert metadata now carries counts and original row-slot indices. An old image can load with the wrong interpretation. Run `scripts/probe-deepseek-1214-cuda.sh <service-exe> <sm_target>` on a CUDA test host.
- Keep comparing full routing and like-sized KV pools. Count accepted visible tokens and include prompt latency. Matching a copy-only sequence does not establish performance on code. The current limiter on the retrieval prompt is processing many small prompt chunks.

## 2026-12-21 · DeepSeek 1214 opt11 performance and code generation

- Both live ranks exported the CUDA source from `03f5136e` and ran with `LUNAFLUX_EXPERT_TOPP=0.70`. The December 20 comparison retained all six experts. Record the running threshold before comparing performance. The eight-request median was 48.73 visible decode tokens/s. The 196-token counting sequence accepted 162/162 drafts and reached 85.61 tokens/s, which overstates performance on open-ended work.
- All twelve short checks passed but this greedy prompt produced invalid Python on three attempts at 384 tokens and a complete 501-token reply at limit 768. Parse the first fenced block without executing it. Line 17 contained `for i, num Kenny in enumerate(nums):`. The opt12 replay above covers both full routing and serial verification.
  > 用 Python 实现一个滑动窗口函数，输入整数数组 nums 和正整数 k，输出每个完整窗口的最大值，时间复杂度 O(n)。请写可运行的函数和两条断言，最后解释为什么每个下标最多出队一次。

## 2026-12-20 · [DeepSeek 1214 live TP2 and verified output](../DEEPSEEK_1214_TP2.md)

- Check both active port MTUs, not just the 4096 capability. On the two GB10s, a queue pair set to 4096 transmitted and retried while both receive counters stayed flat. Negotiate the smaller active MTU and check a maximum stripe and back-to-back sums before loading the model.
- Keep the peer's receive slot live until GPU consumption finishes. A receive completion for the next sequence can precede local send completion. Use two slots and carry that completion forward.
- Do not reuse a single compressor carry after a verification rejection. The committed position selects the paired key, the causal window and the Engram history on both ranks.
- Measure visible completion tokens on real chat. Keep copy-friendly cases separate and check start latency. The TP2 service uses history proposals. The learned DSpark path belongs to the TensorFold control in this comparison.
- In TensorFold 1214 leave TF_DSV41_EXPERT_TOPP unset for full expert routing. Setting it to 1 still enters prune_pass and faulted on both ranks. Exclude termination tokens when comparing the two streaming APIs.

## 2026-12-20 · [DeepSeek 1214 dual Spark preparation and text serving](../DEEPSEEK_1214_SPARK.md)

- The 1214 checkpoint stores six Engram tensors in the preceding layer’s shard. Bind by header name across each stage. Test chat across both ranks after loading. Health and model discovery do not touch the decoding path.
- The old 512 limit was the learned shortlist width. Count template tokens with `lf-chat count`. Keep the two independent budgets and test both 513 and 1,026 positions. At 16,385 positions also check the second-stage block shortlist. A successful count or synthetic last-slot check does not prove end-to-end document retrieval.
- Deploy matching stage binaries and graph modules. Wait for queued work before overwriting the previous hidden state or releasing the stream after a disconnect. Measure the first real chat after both ranks are ready.
- The TP2 harness counts candidate rows with reused allocation data. Measure accepted output on the actual service before citing its numbers. The current service uses a sequential two-stage decode and overlaps only prompt chunks.
- Read the nested 5120-wide EXL3 text profile separately. The V4 FP8 path rejects it. A successful source generator build does not establish a linked 1214 generation path.
- Check the real little-endian Engram magic and the prime-bucket boundaries from the new map. Both ranks need the full EXL3 set and their own two external tables.
- Bind the half-bit width from each trellis shape. Never run the old three-bit decoder on a 2.5-bit allocation. The original expert projection missed the circular bit order, mul1 codebook and both rotations.

## 2026-12-19 · [fdd54b09 service-path benchmark](../GLM_FDD54B09_BENCHMARK.md)

- Check generated code and the loaded image before crediting a new offline plan. The new exporter uses fixed DSA/KDA defaults. The tuner still sends macros that those regions no longer read. The two distinct rank digests in this experiment contained the same instruction bytes as the earlier non-paired-FP32 candidate.
- Use the fixed greedy group to assess the skipped sampler writes. The four free tasks sample at temperature one. The comparison sampler already had the parallel CDF enabled.
- Admission passes the full row capacity as the new decode limit. With an otherwise valid geometry the old scheduler accepted 96, 128 and 256 rows and the new wrapper rejected them. The 64-row workload does not expose that mismatch. Exercise widths separately before increasing prefill capacity.

## 2026-12-19 · [Complete TP2 generation step](../GLM_COMPLETE_STEP_SEARCH.md)

- Pin the prior winning plan as well as its cubin. The frozen recipe predates the numerator and triple changes. Its counters are a different baseline even with identical answers. Remeasure the incumbent on the same pair each time.
- In `cmd/glm_service/worker.mbt` the proposal counter stops after `session.observe`. Both verification and single-step timers start before that call. Split worker time into observation and the remaining pipeline by subtraction. Head wait overlaps and must stay diagnostic. Client residual also includes rounding at both timing boundaries.
- Fix the prompt bytes and MTP policy. Even for unchanged outputs, conditional timing can move visits between widths. Compare the pooled decode wall and actual step count in each batch. Matching just the output hash or the width-three time does not cover this.

## 2026-12-19 · [Offline TP2 compiler](../FUNCTIONAL_TP_AUTOTUNING.md)

- The full export contains 34 KDA and 11 DSA regions. Keep the paired preamble in all three translation units. A change to the cold build target or the device linker needs its own cache identity. CUDA 13 with `-arch=sm_121a -dc` ran two front ends on the main body. The sm_121a-only build skips the extra virtual target.
- The serial bench5 client requires a fresh result directory for each batch. A private LF rank-zero launch also resolves its API credential relative to its run root. Prepare that root outside version control and discard temporary access on exit. Check serving readiness on the restored pair.
- Verify both the per-rank image digests and the complete output vector. Keep three-row latency distinct from amortized time per generation step. A width-three trace cannot predict accepted tokens per step, front-end costs or output length.

## 2026-12-19 · [TP2 throughput gap and CTA stripes](../GLM_TP_STRIPES_2026-12-19.md)

- Separate per-step cost from output per step with glm-throughput-gap.mbtx. Report fixed and free outputs separately. A 92.94 ms three-row result alone would only predict 21.52 token/s at the measured baseline work mix.
- LF_CTA_BANK and LF_CTA_WAVES are experiments only. The routed path finished earlier in isolation but did not narrow rank arrival skew. KDA and DSA together account for two thirds of the measured three-row body gap. A routed branch finishing last does not rank the whole model's optimization opportunities.
- Use a generic activity collector for both engines. A route-enabled library needs LF-specific module symbols and fails on TensorFold. Count prompt passes per request, keep the original trace window limit in mind, and never mix instrumented times with official request totals.

## 2026-12-19 · [TP2 pinned memory and routed tail](../GLM_TP_CRITICAL_2026-12-19.md)

- Inspect communicator channel counts and worker VmPin before diagnosing host compaction. On this pair, setting NCCL_MAX_NCHANNELS=2 on both ranks cut pinned memory from 1,247,760 to 38,996 KiB per process. Leave the system settings alone. Recheck proposal waits and full request latency separately from isolated collectives.
- Use glm-rank-arrivals.mbtx with a paired width CSV to compare local routed and shared completion times. Do not subtract absolute GPU timestamps across hosts. All 6,636 historical three-row layer pairs finished routed work last on both ranks.
- LF_COMPACT_WORD is opt-in. Never reuse a prepared bank across layouts. The combined arm cleared 20 token/s in six four-task rounds but missed the 92.94 ms target. Retest high expert counts and reverse the cold-load order before promotion.

## 2026-12-19 · [TP2 three-row shared expert and host compaction](../GLM_TP_THREE_2026-12-19.md)

- Preserve the generated file preamble in reduced repros. `LF_PAIR_DECODE` is set on the first line, even when absent from the nvcc command. Comparing against the 16-row WMMA fallback missed 12,006 changed Down values. Check both live BF16 activations and FP32 partials against the complete frozen cubin.
- Check kcompactd0 runtime with GPU read latency on the same host. In two independent 144 s captures all 12 sustained slow windows overlapped compaction. Scan totals can post after the window. The 32 s retry is a backoff, not a periodic GPU clock event. Do not change shared sysctls or drop slow samples.
- Keep hardware and kernel probes out of request timing. `LF_SHARED_THREE` is opt-in. A faster isolated shared warp need not shorten the critical path when routed work overlaps it.

## 2026-12-19 · [TP2 read stalls and isolated bank experiment](../GLM_TP_READ_PATH_2026-12-19.md)

- Build both arms from the same generated CUDA source and compare ELF code by symbol. Reusing cedarc changed 42 grouping kernels even with live-group clearing disabled. The matched pair differs only in prepare, Gate/Up and Down. Leave LF_SECTOR_BANK off.
- Separate hardware diagnostics from formal requests. On .178 a single GPU reproduced periodic slow reads even with a 2 MiB working set and no NCCL. Compare the same 16 KiB addresses with ca and cg before attributing a stall to external memory. No direct memory or fabric clock counter was available.
- Compare attempts, width mix, per-width latency and total elapsed time together. The unchanged pooled MTP policy can still choose different widths when the measured costs vary.

## 2026-12-19 · [TP2 sectors, wave tiling and MTP cost](../GLM_TP_SECTORS_2026-12-19.md)

- Align the packed record for its final expert slice. The scratch address is reused for all experts and cannot tell even and odd positions apart. Prepare the two banks independently before comparing kernels.
- Report the same-width time and total verification time alongside the mean. The marginal policy reduced mean time by preferring two rows while increasing the number of attempts and total latency. Leave it opt-in.
- Use quiet timing runs as well as instrumented ones. Frequent device queries can perturb the baseline. Experimental plans return HTTP 503 on metrics with production readiness disabled. Verify the two rank workers and the authenticated warmup, and require readiness again after restoring the resident.
- Separate the two local clocks. KDA and HC slowed before the routed kernels on .178 and the peer arrived early. Power events, recovery counters and SM frequency did not explain the full episode. The collected intervals do not measure memory clocks.

## 2026-12-18 · [TP2 expert replay and collective entry](../GLM_TP_ARRIVAL_2026-12-18.md)

- A long first attention reduction precedes every routed expert in that pass. Compare the previous head and draft handoff, the first embedding and the two local times to the reduction. A long NCCL span alone cannot distinguish peer arrival from NIC transfer.
- Use a separate replay export for route IDs. Never print device diagnostics to the worker's framed stdout. Reset the device log only with an empty queue and collect it after request completion. Verify both ranks' route files and the committed token digests before comparing.
- Use input chunks, width history and logical pass together. Even identical output tokens can have different MTP tilings. The arrival bounds assume overlapping collectives and a fixed rate over one pass. Reject inconsistent bounds.

## 2026-12-18 · [TP2 paired KDA loads, HC registers and rank skew](../GLM_TP_LANES_2026-12-18.md)

- K32 pairs contain adjacent logical coefficients. In the half-warp reader keep odd and even accumulators separate and undo the permutation before reducing. Check two and three rows against the previous served cubin, including the low bits.
- Use the unrolled slot as the HC stripe index. Computing it as column / workers passed bitwise tests and memcheck but put 64 bytes on the stack in all 90 tail kernels. Check the AOT resource report and local loads/stores after regeneration.
- Pair ranks by capture window and logical pass, checking width. Host clocks can differ by seconds. Collective intervals include peer waiting. Compare both local timelines and record each process's effective CPU set before attributing a long step to the interconnect.

## 2026-12-18 · [TP2 KDA packing, prefix projections and HC](../GLM_TP_PACKED_2026-12-18.md)

- Check defines in the **exported rank source** as well as the nvcc invocation. LF_PAIR_DECODE selects the scalar fold for two and three rows. The first packed MMA implementation passed the weight permutation check but changed bits for those widths. Restore the logical lane order before the FP32 reduction and check the served cubins.
- Upload each private KDA output matrix once, run its in-place `_15_k32_pack` once, then bind `_15_k32`. Use matching executable and AOT exports on both ranks. Repacking resident weights corrupts them. The retained DSA variants take positions as a fifth argument. Skip only index Q and weights when every live row fits, and keep index K and history current.
- Profile the new symbols explicitly. A lower static barrier count does not establish that the active path executed fewer barriers. Compare HC tail separately from deferred post/pre and report the remaining conditional DSA launches.

## 2026-12-18 · [TP2 prompt stripes and MTP yield](../GLM_TP_PROMPT_2026-12-18.md)

- The 148-byte MTP frame covers 32 committed rows. Wider non-production sharded MTP targets need a residual offset for each stripe, an ingestion fence before host frame reuse, and exactly one terminal query. Keep the AOT capacity in sync with the plan. At 262144 context, 64 rows fit the existing envelope but 96 exceed it on rank 0. Do not widen the resident plan from this test.
- Reconcile the profiler with actual prompt chunks. Four LF windows now use 2,2,3,2 chunks, while TF uses 1,1,1,1. After any restart bind capture to the current PID and directory, then verify sealed records before unloading. Exclude a drained 503 warmup and rerun the complete set.
- Track MTP depth mix and same-width time separately. This candidate saves prefill time but increases aggregate verification latency. In the copy window, slow overlapping Gate/Up on rank 1 coincided with long rank 0 collectives. These are concurrent spans. Keep the experimental switches out of production.

## 2026-12-18 · [Six-path TP2 candidate](../GLM_SIX_TP_2026-12-18.md)

- PrefixDenseE4M3 now requires the striped `_index_scores_v2` AOT symbol. Re-export both ranks with the matching executable. An old one-tile kernel on the reduced grid would silently leave part of a long query unscored. Keep the original symbol for other score plans.
- Allocate the retained-attention output for the full row capacity even for a short synthetic batch. Both kernels zero inactive rows before checking the live count. A probe sized for three rows passed a value check but failed memcheck. The corrected 32-row probe passed memcheck and leak checks.
- Keep adaptive timing separate from quality and compare total wall time, verification count and committed output together. Fewer drafts can increase target forwards. The synthetic prefill probe reuses one bank and did not predict actual prefill speed. Include a fresh all-request baseline after warmup.
- The six-way result is a test candidate. The 92 ms and 20 token/s aggregate goals are still open. Keep production on its pinned artifact set.

## 2026-12-18 · [Warm TP2 kernel ledger](../GLM_STEP_LEDGER_2026-12-18.md)

- Run long controlled windows after warmup. The 16-token TF trace overstated steady-state per-layer time. Reconcile kernel unions on each GPU separately. LF sampling runs on rank 1, so rank 0 kernel gaps must not be added to sampler timings.
- TF may stripe a single prompt embedding across multiple HC and stream-mean groups. The last group precedes logits. Copy-heavy verification can reach eight rows, so keep its widths separate from fixed two/three-row comparisons.
- The short GLM trace launched 65,536 index-score blocks per call even with all candidate pools selected. Preserve key and pool updates if skipping redundant query or scoring work. The 2,051-slot retained-index scan also remains live on the short path.

## 2026-12-18 · [TensorFold TP2 layer comparison and stable routing](../GLM_TP_MATCHED_2026-12-18.md)

- TF embedding groups include draft-only work. For the measured build, require two HC pairs per layer and check the target row count against top-k. Fixed sharded LunaFlux uses the previous interval's completed draft winners plus one. Neither launch grid gives the number of distinct routed experts. Use identical synthetic routes in the two native kernels to isolate that cost.
- When every group is eligible, group ranking has no effect. The warp path must break ties on the smallest index, reject invalid inputs, and preserve selected-order normalization. The ordinary layer CSV stays at 26 columns for glm-piece-balance. Only sharded mode adds verification width and projection columns.
- Always inspect both ranks when collective times increase. In one captured window rank 0 spent 34–38 ms per step in collectives while rank 1 spent about 3.3 ms and slowed across unrelated compute kernels. Collect per-device clocks and utilization alongside future trials. The route win alone did not materially change request throughput.

## 2026-12-18 · [KDA pairs, Down scales, prompt grouping and conditional MTP](../GLM_TP_CONDITIONAL_2026-12-18.md)

- Compare committed tokens per second and total verification time. On identical outputs, conditional depth required 24 additional verifications despite a higher draft hit rate. Profile windows can differ in forward count. Use 0 for DECODE_STEPS in glm-layer-times.mbtx and compare totals per window before claiming a kernel win.
- LF_DOWN_PAIRS changes the last 64 bytes of each Down weight record. Prepare both banks independently. Compare with LF_COMPARE_DOWN_PAIRS on top of the packed interleaved probe. The four experiments remain off by default.
- The GLM trial can use a private kernel root with the sharded proposal module, sampling module and inventory, leaving the resident proposal untouched. Keep experimental readiness out of the public routing pool. Remove the temporary credential link after stopping the trial.

## 2026-12-18 · [K32 interleaved expert experiment](../GLM_TP_INTERLEAVED_2026-12-18.md)

- Use separate prepared banks for comparisons. Pairing gate and up moves the first global multiplier, and testing with two identical multipliers can hide a wrong offset. Verify every K32 record and the down plane before timing.
- LF_GATE_TRANSPOSE leaves down at 59 registers. LF_EXPERT_TRANSPOSE enables both projections and overrides that choice. The narrow register rotation uses LF_K32_DOUBLE_BUFFER. LF_K32_INTERLEAVE applies to both narrow and full group readers.
- Only grid-stride kernels may publish the one-byte lf_grid_<function> hint under lf_resident_grid_v1. Occupancy is queried during ordered executor setup, before capture. Verify actual CUPTI grids independently of the harness. On these GB10s gate/up used 240 blocks and down stayed at 256. All four AOT switches stay experimental.

## 2026-12-18 · [Transposed BF16 expert groups](../GLM_TP_TRANSPOSE_2026-12-18.md)

- The original K32 warp already shares each weight record across grouped jobs. Transposing the operands for up to eight jobs halves HMMA and scale conversions but leaves 128-bit weight loads and E2M1 pair conversions unchanged. Keep LF_EXPERT_TRANSPOSE off by default.
- On both ranks, routed gate/up improved and down regressed. Measure them separately and inspect the concurrent MoE union. The combined down kernel increased from 59 to 66 registers per thread despite fewer live accumulators in the narrow branch.
- Use LF_COMPARE_PACKED with LF_SCALE_MANTISSA to exercise nontrivial E4M3 byte selection. Compare all three published buffers with memcmp. Include eight and nine jobs per expert to cover the exact fallback boundary.

## 2026-12-18 · [TP2 pieces and rank balance](../GLM_TP_PIECES_2026-12-18.md)

- Pair MoE union durations by capture window, step and layer before taking absolute differences. The slower GPU can change from layer to layer. The two TP ranks already split each expert's intermediate dimension.
- Compare two-stream row splits against the intact block as well as serial splits. At 32 rows the additional work exceeded the overlap savings for both KDA output and shared experts. Keep the split in the probe.
- Leave LF_STRIP_GEMV, LF_BALANCED_TILES and send_shard_first off by default. Identical digests preserved the existing 10/12 score, but the combined run reached only 18.16 token/s and 107.47 ms/verification.

## 2026-12-18 · [TP2 target and MTP profiling](../GLM_TP_FRONT_2026-12-18.md)

- Keep the publication adapter in a separate benchmark build. Its contract is FP32 sum immediately consumed as BF16 at 90 GLM sites. Using it for arbitrary all-reduces loses low bits. Never install that build as the default worker.
- Use zero decode steps in scripts/glm-layer-times.mbtx for full variable-length MTP traces. Shared and routed experts overlap. Read moe_busy for their union. wire_cast_overlap isolates conversion work actually hidden by NCCL.
- With identical committed digests the candidate improved four-task throughput by 2.2% but regressed fixed-64 time by 5.0%. Preserve slow prefill samples. The Q4 vector loads and expert prefetch have no reliable standalone win.
- The old resident proposal module lacks lf_pack_vocab8. Use the sharded control head for the Q4 probe. The same 62 NCCL initialization API reports appear with native AllReduce and the split harness on both hosts. Compare against that control before attributing sanitizer output.

## 2026-12-18 · [TP2 wire accounting and protocol comparison](../GLM_TP_WIRE_2026-12-18.md)

- `traffic-sites` prints rank-local payload per row. Use the worker's submitted width histogram, not output length, to count the work. Port data includes prefill, rejected rows, vocabulary and transport overhead. Rank 0 used rocep1s0f1, rank 1 rocep1s0f0.
- The inherited worker previously dropped `NCCL_PROTO`. Both ranks now accept the same optional operator setting. Verify the worker environment, not just the launcher. Keep auto as default. Simple cut fixed-length TX by 37% with the same outputs but did not improve verification latency.
- TF whole and split prompt paths differ. For an even prompt the split path sends half the FP32 rows to their owners and returns half the BF16 results. Rounding the partial sums before reduction is not equivalent. The 45-layer CSV is a model calibrated against aggregate counters, not a per-layer hardware trace.

## 2026-12-18 · [BF16 tiles, prompt timing and Q4 placement](../GLM_TILE32_MTP_2026-12-18.md)

- Keep `bf16-mma` opt-in. Rebuild the AOT expert bank and service together. The byte count is unchanged but the K32 lane order differs. The changed accumulation order shifts greedy decode. The 17 boundary case again exhausted 1024 tokens without an answer.
- High expert overlap overstates the speedup. Pair a repeated-expert case with a disjoint one. The 3×8 case improved 49%, the 3×24 case regressed 1%. The 4 GiB racecheck harness ran out of host memory. Two workers and a 24 GiB test limit passed.
- `draft_local_q4` and `draft_sharded_q4` are alternatives. Removing 2001 shard calls preserved every committed decode digest but did not speed up the workload. The shard window includes local work. Do not subtract it twice or attribute all of it to the network.
- Measure prefill separately. The scheduler chunks at 32 rows and the draft history handoff caps ingestion at 32. Widening the prompt requires changing both. Do not count throughput excluding prefill as meeting the 20 token/s user target.

## 2026-12-18 · [Sharded Q4, direct BF16 and dense prefixes](../GLM_SHARDED_MTP_2026-12-18.md)

These options are diagnostic. Keep all three off in the resident plan.
Both ranks need the Q4 proposal module. The upper shard borrows the
egress table, whose slot depends on the presence of an embedding. The
second draft needs both the provisional position and the previous-hidden
flag. Use the established peer channel only after the ready barrier.

Check fixed-output prefill separately from draft latency. A faster local
half-table projection coincided with slower full requests. Direct BF16
changes target arithmetic, and dense prefix traversal changes reduction
order. The score/sort bypass must leave pooled-key production live for the
first ranked row. Recheck positions 2050 and 2051, a stale page generation
and the incomplete tail. Count empty answers even when HTTP, completion
and aggregate score gates all look healthy.

## 2026-12-18 · [Causal MTP and transport](../GLM_CAUSAL_MTP_2026-12-18.md)

The first routed layer (index 3) used one FP4 activation maximum across
the entire verification window. An unaccepted suffix could change row zero.
Test before quantization. Use token-pairs for adaptive MTP and regenerate
both modules. Each scale belongs to the original token, including after
grouping by expert. Keep the eight jobs of a token together for down input.

Only a Bf16Round head may use compact_logits. Packing changes the gather
width on both ranks. draft_int8 uses a separate proposal.cubin and never
replaces target tables. Check both accepted tokens per verification and
cost per delivered token. An equal 32-bit committed-input fingerprint is
supporting evidence, not a comparison of every hidden state.

## 2026-12-18 · [Warp-packed experts and depth selection](../GLM_WARP_DEPTH_2026-12-18.md)

For the experimental three-row MTP plan, keep fixed depth when comparing
weight layouts. Pack the candidate bank once at startup, retain independent
reference bytes during alternating probes and budget one expert of scratch.
A collective graph for every exact width needs a distinct queue per width
before the interval queues. Do not alias the third queue to the second.

Dynamic depth changed even the visible greedy prefixes between seeds.
A lower mean verification time can hide more target frames and unfinished
answers. Count empty completions, compare repeated fixed-length greedy
outputs and review each seed before considering promotion. The diagnostic
plan intentionally reports HTTP 503 on readiness and metrics while serving
authenticated benchmark requests. Check the metrics body, model identity
and the worker PID for this case only. Keep normal readiness checks for the
resident service.

## 2026-12-17 · [Verification cost and sampler](../GLM_VERIFY_COST_2026-12-17.md)

The 3-slot full sampler now stages 2048 doubles per CTA and keeps one
ordered FP64 accumulator. All threads of a live stochastic row must enter
finish before any per-lane return. Retain the final status-read barrier for
short top-k rows. Test both sides of 2048 and 4096 with full_sampling_probe.
Export the sampler separately even when rank source hashes are unchanged.
The rank 1 sampler owns the decision. An update only on rank 0 cannot
demonstrate an end-to-end improvement.

Do not compare a TensorFold decode/round with LunaFlux verification_ms as
if they time the same region. Count actual draft launches to separate
1/2/3-row work, including page tails. Profiled calls are never timed
acceptance runs. Direct register reads of packed FP4 fragments regressed
all six shapes. Reuse the layer-4 paired probe before changing transport.

## 2026-12-17 · [GLM depth-two verification](../GLM_CHAIN_TP2_2026-12-17.md)

The serial three-row ABI has two private checkpoints. On a mismatch at
draft index i both ranks retain i+1 input rows and deliver the target's
correction after the matched samples. Never publish before both restores.
The second proposal uses a provisional KV entry. Keep the head's committed
cursor at the start of that entry and overwrite it at the next physical
ingest. Clip depth at the KV and page boundaries. Slots also size the
vocabulary gather and sampling module. Re-export both when changing slots.

Compile the larger sm_121a module outside timed trials. A 3 GiB compiler
cgroup was killed during assembly. A 6 GiB limit worked. Probe one-row
references using the same module symbols as the three-row run, regardless
of live row count. Use non-streaming HTTP with explicit effort, sampling
and seeds to obtain comparable usage from both engines. Check prompt
length and cache hits before comparing elapsed time.

## 2026-12-17 · [GLM retained pairs](../GLM_PAIR_VERIFY_2026-12-17.md)

Use the same two-row plan and compiled module on both ranks. In the serial
tail layout the second recurrent slot holds a checkpoint after row zero.
Never expose it as an allocatable request slot. A missed proposal still
produces a valid target sample. Wait for both physical frontiers before
publishing it, then ingest only that row on the next proposer call. The
rejected absolute position is overwritten before the next sparse query.
Wider windows still need replay of the matching prefix and independent
target verification, with enough distinct control epochs for every shrink.

Matching a recurrent projection alone does not establish model parity.
Shared-expert projections have a separate decode branch. Test the exported
module and compare fixed-seed outputs before accepting a latency result.
Run the managed-memory probe between model loads on these GB10 hosts.
The resident model can leave insufficient space for a second CUDA context.

## 2026-12-17 · [GLM proposal and overlap experiments](../GLM_PROPOSALS_2026-12-17.md)

Keep the serial index tail and single-request admission together. Four
output slots can represent four consecutive positions of one sequence.
Only advance the proposer on physical target frames. The scheduler still
receives one sampled token per plan, so consuming cached receipts twice
would duplicate positions. Preserve page generations and the sampled RNG
offset across those receipts. Reserve the backup and draft weights in
addition to the base stage. The complete rank-zero MTP bank exceeds the
100 GiB ceiling at 524288. A smaller trial cannot qualify that context.

## 2026-12-17 · [Paired decode and F32 local sums](../GLM_TP_PROFILE_2026-12-17.md)

Local F32 addition changes which values round before and after AllReduce.
On both Sparks it passed its own numerical oracle and cut transmitted
bytes by two thirds, yet a fixed-seed analysis exhausted its output cap.
Keep the previous default. Re-export both AOT modules for any change to
the reduction policy. Pair sealed activity windows by step and collective
order because host clocks differ. Check fixed workloads and complete
answers independently.

## 2026-12-17 · [MiaAI-Lab dual-Spark comparison](../GLM_MIA_SPARKS_2026-12-17.md)

The 1104 recipe's startup pin, README benchmark and latest live run differ.
Separate decode from request time, active streams from slots, and file
copies from new code. Tokens per verification round omit the cost of
drafting and extra rows. Measure both before projecting a speedup.

## 2026-12-17 · [GLM verification rounds and TP payload](../GLM_TP_ROUNDS_2026-12-17.md)

Compare delivered tokens per verification round before attributing a speed
gap to the fabric. The previous TensorFold service used MTP and copies.
Use `glm_service traffic KERNEL_ROOT MANIFEST` for collective input sizes,
not elapsed time. One emitting sequence still pays for four vocabulary
slots. Local BF16 reduction changes rounding and needs matching AOT modules
on both ranks. The diagnostic does not enable it.

## 2026-12-17 · [Checkpointed CDF](../GLM_CDF_2026-12-17.md)

The sampler reuses the last weight of each 32-entry tile as a running
prefix. Never add it a second time during replay. The nucleus search
includes equality, the draw excludes it. Keep the CPU oracle and the
serving replay separate. Recover the previous AOT names from each
rank's resident.pre-cdf.json while stopped as a pair.

## 2026-12-17 · [Full-logit sampler](../GLM_SAMPLER_2026-12-17.md)

The existing sampler executor can load the new AOT without an ABI change.
Keep the full logical bitonic schedule. The first warp-local launch owns
the suffix. Compare both active-row shapes with the paired CPU-checked
probe before changing the schedule. Profiled kernel sums are not request
latencies. Use the serving manifest to identify the loaded sampling module.

## 2026-12-17 · GLM 5.3 Flash on two GB10s

Rank 1 binds only after loading the modules. Start the pair together.
Rank 0 now tolerates refused connects inside the existing startup deadline.
It never replays an established channel. A successful plan alone does not
establish readiness. Check both processes, the served model and an actual
authenticated turn, including the former client alias `glm-5.3.flash`.

Use separate `context` and `max_new_tokens` in a long-context service plan.
For 524288 / 32768 the measured pair used 32 rows, 4 slots, 4 lanes,
32769 pages of 16, latent BF16, row-scaled E4M3, 102400 MiB per rank and
1280 MiB reserve. One full window fits the plan. Full-window throughput
was not measured. Regenerate both AOT modules after a geometry change.
The canonical GLM template uses low effort. Other explicit efforts are
rejected. `use_generation_config=true` opts into the checkpoint temperature
and top_p defaults. Qualification plans retain greedy decoding when absent.
Inspect finish reason and visible content. A greedy 1024-token completion
exhausted its budget inside reasoning and returned HTTP 200 with no answer.

## 2026-12-17 · Qwen3 short windows on Spark

Reconvert numeric weights and rebind the plan after changing the context
in a private config. Reusing the full-context artifact fails admission.
The archived SM121 v12 export rejected a 544-page decode split. The
4352-token trial used 1152 pages of eight tokens, 32 query rows and
32 query tokens. The deployment window alone does not size the pool.
Use [native replay](../../cmd/qwen3_native_replay/README.md) for turns.
The benchmark bridge ignores EOS. Two restaged launches aborted before
readiness, so verify process health and an actual turn before admission.

This note collects the main repository entry points, verification commands, and operational constraints needed to pick up engineering work safely.

## Entry Points

- Module manifest: [moon.mod](../../moon.mod) (`vectie/lunaflux`, preferred target `native`).
- Production CLI: `cmd/lunaflux/` exposes `run`, `doctor`, `plan`, `bench`, `inspect-kernels`, and `reference`, plus visibly named `legacy-*` compatibility commands.
- Device worker binary: `cmd/device_worker_child/` runs the isolated per-accelerator worker process spawned by the service process.
- Core control packages: `contracts/`, `config/`, `tokenizer/`, `model/`, `scheduler/`, `kv/`, `prefix/`, `sampling/`, and `service/`.
- Execution and kernel packages: `engine/`, `kernels/`, `compiler/`, `device/`, and private CUDA bindings under `internal/cuda/`.
- Auxiliary diagnostics and exporters: additional binaries under `cmd/` (such as `cmd/two_spark_worker/`, `cmd/glm_service/`, and `cmd/lunaflux_bf16_candidate_export/`) support model-family diagnostics, two-Spark runs, and offline AOT candidate export.

## Build and Verification Commands

The macOS workspace is for editing, reading, and file transport only. Run MoonBit builds, checks, tests, and benchmarks on the Linux host `192.168.2.191`, keeping active caches on its NVMe and recovery archives on its archive HDD.

For ordinary package edits, run the focused local wrapper on every affected package:

~~~sh
scripts/check-local.sh engine/device_step engine/device_worker
~~~

For completed phase or release boundaries, run the full native suite and static boundary gates:

~~~sh
moon info
moon fmt
moon check --target native --deny-warn
moon test --target native --deny-warn
scripts/validate-boundaries.sh
scripts/validate-cuda-abi.sh
scripts/validate-oci-packaging.sh
~~~

For operator preflight against a digest-pinned deployment root (no GPU open, child spawn, or socket bind):

~~~sh
moon run --target native cmd/lunaflux -- doctor ABSOLUTE_DEPLOYMENT_ROOT#sha256=<64-lowercase-hex>
moon run --target native cmd/lunaflux -- plan ABSOLUTE_DEPLOYMENT_ROOT#sha256=<64-lowercase-hex>
~~~

Documentation-only edits require Markdown and fence checks plus `git diff --check`. They do not require MoonBit, sanitizer, hardware, soak, or release campaigns.

## Key Operational and Development Notes

- **Native ABI floor**: the Linux process owner relies on GNU `posix_spawn_file_actions_addclosefrom_np`, so target hosts need glibc 2.34 or newer. Ubuntu 20.04 (glibc 2.31) is unsupported as an execution target.
- **Startup versus token-step boundary**: authenticate deployment roots, manifests, AOT artifacts, and live device identity once at startup. Token-step scheduling and execution must avoid heap allocation, cryptography, filesystem scans, and diagnostic host/device round trips.
- **No runtime payload hashing**: runtime loaders treat supplied digest fields as association labels and verify bounded structure, geometry, and ABI compatibility. Acquisition checksum verification belongs to deployment tooling.
- **Strict package boundaries**: `scheduler/` must never import HTTP, model-family, or device-backend packages, and `internal/cuda/` concrete types must never leak across public APIs. Keep files under 500 lines unless an architecture decision in `docs/DECISIONS.md` justifies an exception.
- **Evidence scope**: check [STATUS.md](../STATUS.md) and [PLAN.md](../PLAN.md) before citing release readiness. Sealed single-GPU BF16 evidence does not carry over to quantized, tensor-parallel, or newer multi-model diagnostic paths.
- **Further reading**: see [DEVELOPMENT.md](../DEVELOPMENT.md), [OPERATIONS.md](../OPERATIONS.md), [DEPLOYMENT.md](../DEPLOYMENT.md), and [AGENTS.md](../../AGENTS.md).

## 2026-12-23 · Root and delta KV

LunaCake retains one encrypted root per compatible token prefix per rank.
LunaFlux links at most one root to each sparse child. Split every plane
at its own page boundary in both dense prefetch and sparse lookup. Keep
the lane's reference through the child and release it only after the last
reader. Side rings are always private to each checkpoint. The lease book
charges the same rings plus only the child's extra positions. A root
cannot grow while referenced, and children cannot outlive it.

Index both ranks in ascending id order and validate the hottest chain
before serving. Cold catalog entries do not count as hits until both ranks
have verified the extents and rechecked the same grant. A failed root
invalidates its children. A failed leaf permits fallback to the root.
A grant-only scan must use the optional v3 inspection ABI. Never point
a legacy worker at the new worker's directory pair.

The scoped service, lease, tier and bridge target passed 75 tests and the
bridge passed ASan/UBSan. Native suite 5812/5822 on the release snapshot.
The same ten GLM packed execution tests failed in the pre-change run.

### Release evidence

Production uses the prefix service 52fc1bd89632 with LunaCake 2bdf9678a53b
and the previous 9781c96a5856 cubin. Both startup lines still have
packed=false replay=false dense_tiles=false. The 2,146.66 input tokens/s
result belongs to the [opt-in packet trial](../DEEPSEEK_1214_EXPERT_FIX.md#one-uncached-pass-on-178-and-179)
with cubin e452f9d57b62, dense weights, replay and a single 32K pool.
The final test action restored the eight-lane service. The newest executable
alone does not select the trial. On both ranks record the matching executable,
cubin, provider, pack mode, replay eligibility, lane count and context
together. Compare the same inputs, server work times and peak memory with
and without checkpoints before advertising a promoted result.

## 2026-12-23 · Dense prefill on the paged 1214 pair

The eight-lane production program b2ae3219caef on the 9781c96a5856 device
image with LunaCake 2bdf9678a53b uses 2,048 rows, four heads, FP8, pack
mode 5 and replay. Restored, checkpointed and multimodal requests use
the full KV path. Include the packing mode in the recovery domain and
keep the previous archive separate. Never replace this image with the
earlier single-lane trial image without checking the newer decode ABI.

4,859 and 9,500 cold ledger prompts in forward and reverse order,
no cache, greedy. Leader loopback first text 2278.2 / 4292.1 / 4346.9 /
2358.8 ms, 2163.15 input tokens/s aggregate. Both public client paths
answered correctly. Real 8-way sharing on a registered 30,720-row
prefix reused 215,040 rows across eight requests. The runtime accepted
524,288 inputs with 16,384 output in the estimate probe and rejected
one extra token. No full-window decode is implied.

Linux native check and 76 targeted native tests passed. Full suite
5752/5762. The ten failure lines matched the prior GLM packed expert
and recurrent test baseline. Keep this limitation visible. See the
paired release notes in LunaNexa docs/PAIRED_RUNTIME_RELEASE.md.

The follow-up 666d9e498852 build uses a ratio of decayed microseconds
and rows for scheduling. Do not average per-strip rates equally. A one-row
replay tail once pulled the estimate down to 169 tokens/s after a 31,395-row
request finished its prefill in 11.445 s. The cache format stays identical.
77 targeted tests passed, full suite 5753/5763 with the identical ten
pre-existing GLM failures.

## 2026-12-24 · TP2 tiled FP8 Markov and Split-KV sweep

[Measurements, reproduction and seven stages](../DEEPSEEK_1214_FP8_SPLIT_20261224.md).
Keep six-row four-way K. Markov W2 arrives tiled by half8 vectors. Read that
layout before quantizing and preserve each 4,040-word shortlist. FP8 saves
0.145 ms per step in the correction kernels. The single-run aggregate improved
0.43%, with four of ten lengths faster end to end. Leave Split-KV disabled.
The effective key count saturates at 640 and explicit splitting lost all ten
lengths. First-content timing can clip the first draft embed, so classify
that graph by its last pick before attributing the partial interval.
Both ranks restored the original service. Public JSON and SSE passed.
Native 5765/5775, with the same ten GLM fixture failures as the paired baseline.

## 2026-12-24 · Independent Gate/Up and host handoff tests

Build on .191 and run standalone probes on the idle .176 GB10. A loaded
service can leave several GiB available to Linux yet fail to create another
CUDA context. No serving process was stopped. See the
[counter and timing ledger](../DEEPSEEK_1214_CORE_20261224.md).

Rotate separate weight buffers before selecting a schedule. Reusing one
buffer reversed the ranking against x3ld. Use a unique status identifier in
the driver check macro: a local named e shadowed the expert ID in scale
copies in the old reference probe. Check the scaled output before timing.
The combined host staging span was just 0.036 ms per step in the archived
request. CUPTI strongly changes graph submission costs. Keep first graph
creation, unprofiled replay and traced gaps separate. No production switch.
