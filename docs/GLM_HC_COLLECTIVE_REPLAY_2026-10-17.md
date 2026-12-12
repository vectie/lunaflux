# Parallel HC and collective-inclusive replay

Continue from `GLM_BULK_EXPERT_2026-10-17.md`. The measured decode HC region
is 12.983 ms. It contains 16,384-add serial control folds. The executor still
submits 91 compute graphs separated by 90 collectives. These profiled durations
are hypotheses for removable dependencies, not an additive attribution of the
unprofiled 36.86% completion gap.

## Implementation contract

* Reuse precision IR's explicit tree square/dot laws. Reassociation defines a
  different finite-precision program. It is not an exact rewrite of ordered
  addition and agreement with vLLM is not a correctness proof.
* Physical HC planning owns reduction partition geometry and legal fusion.
  Fuse collapse/normalization only while preserving the BF16 intermediate
  publication, normalization law and each scalar rounding boundary. Hardware
  instructions belong exclusively in private CUDA lowering.
* Parallel IR owns a fixed-shape collective-inclusive execution graph. Capture
  is startup-only, with stable addresses, ordered rank agreement, explicit
  memory reserve and retained communicator/buffer lifetimes. No live-request
  capture, variable NCCL count inside a fixed graph, or removal of cancellation
  and terminal retirement is permitted. Unsupported shapes retain an explicit
  prepared path, not silently mis-sized collectives.
* Comparison, error measurements, profiler interpretation and quality decisions
  remain outside compiler/runtime. No payload hashing or integrity scans.

## Bounded experiment

At most three HC candidates and two capture variants, followed by separate
HC-only, graph-only and combined full-model ablations against the retained
whole-tile baseline. Use identical literal inputs, output-token vectors,
unprofiled alternating trials, selected-symbol/graph evidence, affected
sanitizer/leak/cancellation tests and a separate vLLM comparison. Retain failures
and regressions. Do not equate microkernel benefit with request benefit.

Keep the original GLM service running during source work. Stop only its exact
head/worker containers for physical tests, leave NFS untouched, and restore the
same containers afterwards through successful health/model responses. Each
task owner stays within 100 GiB and zero swap. Independently maintain at least
16 GiB host MemAvailable on each Spark. No concurrent benchmark GPU owners.

## Validation before full-model ablations

Implementation `1251a565` propagates both alternatives through the plans,
lowering, frame binding and explicit checkpoint CLI. Defaults are unchanged.
The clean ARM build peaks at 797.4 MiB with zero swap. The HC experiment
`/tmp/lunaflux-glm-hyper-tree-20261017-v1` passes all four geometry cases and
live-row/tail/identity controls bitwise against an independent staged renderer
of the **same tree arithmetic**. Full GPU memcheck/leak, racecheck and synccheck
report zero errors. This is not bitwise equivalence to ordered reduction or a
vLLM quality claim. Its serial tree oracle is not a production speed baseline.

The first full native suite was 5,182/5,183: the new cancellation fixture lacked
capture API redirects and incorrectly passed fake handles to the real ABI.
The repaired fixture's collective and cancellation tests pass 6/6. Native
ordered-executor and NCCL graph lease/sequence/cancellation ASan/UBSan gates
also pass. Graph teardown now discards executable/raw graph references before
NCCL abort, retaining operand leases until stream drain and executor close.
Otherwise NCCL abort can wait for references owned by the graph itself.

After the fixture repair, the complete native suite passes **5,184/5,184**.
Full-model ablations are in progress. The first capture attempt
`/tmp/lunaflux-model-bench-glm-collective-graph-20261017-v1` fails before requests
with `Busy` while NCCL's lazy connection jobs are outstanding. Both ranks close
their CUDA contexts, zero swap. Preserve this failure, not a timing sample.
The startup poll-count cutoff has been replaced by an explicit caller-supplied
monotonic timeout (default 60 seconds). Replay performs no clock reads.
vLLM additionally warms up NCCL before capture. Whether warmup is necessary
here must be distinguished from an artificially short polling budget.

Fusion is
collapse plus normalization, preserving the BF16 intermediate. It is not yet
vLLM's cross-layer post/pre fusion.

## Separate full-model ablations and capture repair

HC-only runs `glm-parallel-hc-20261017-v1/v2` are repeatable, but change the
generated token IDs for three prompts. The three unchanged-output requests
improve from 885/902/545 ms to 779/812/505 ms in repeat two (7–12%). Aggregate
time is misleading: the first answer now emits eight tokens instead of four.
The tree arithmetic remains an explicit alternative, not a quality-approved
default. Both ranks close cleanly, zero swap, with the host reserve respected.

The longer startup timeout permits capture without adding a warmup. The
capacity-only graph run `glm-collective-graph-20261017-v2` completes inference
but regresses: an eight-token case rises from 902 to 1,307 ms, and a three-token
case from 545 to 672 ms. It communicates 64 rows at every decode site instead
of one. These are provisional request timings from a lifecycle-failed run,
not a successful benchmark gate.

The egress rank then stalls in NCCL teardown. A scoped debugger backtrace
finds `commDestroySync -> ncclCommPollCallbacks -> ncclIntruQueueMpscDequeueAll`:
the checkpoint caller's reverse-order defer aborts its communicator before
closing its graph-owning stage. The exact task unit was terminated after TERM
failed. Original service containers and NFS were not modified. Failure logs
are retained in that experiment root. The caller now closes rank/stage before
aborting the communicator, including error paths.

The second schedule is a pure parallel-IR row-bucket plan: one-row decode and
capacity-bounded prefill. Both graphs are prepared at startup. NCCL retains
each graph's operand leases separately from transient submissions. Each replay
advances only the logical site count, never the total captured lease count.
Graph references retire before communicator abort. No runtime allocation,
clock, capture or change to kernel arithmetic is added to replay. Alternating
bucket replay/cancellation and native reference-balance/ASan/UBSan tests cover
both graph lifetimes. The source-pinned `fc4c10ad` ARM build passes (749.7 MiB,
zero swap), affected tests pass 154/154, and the complete native suite passes
5,185/5,185 with the existing warning exclusions unchanged.

The repaired graph-only run `glm-collective-graph-20261017-v3` completes normally
on both ranks, records two prepared graphs and explicit closed CUDA contexts,
and retains all six baseline output-token sequences. Timings (ms) are
576/498/911/920/921/562 versus 565/483/885/902/902/545: **2.48% slower** in total.
Prefill/first-token time sums to 1,958 ms versus 1,826 ms (+132). After-prefill
time is 2,430 versus 2,456 ms (−26). This localizes the aggregate regression to
prefill without assigning every millisecond to NCCL. Minimum observed host
availability is 21.803 GiB. Process peaks are 63.86/62.15 GiB and swap is zero.

The inspected vLLM source explicitly distinguishes these regimes:
`../vlm/vllm/config/compilation.py:630` describes full decode graphs and piecewise
prefill/mixed graphs. `v1/cudagraph_dispatcher.py:167` constructs separate legal
keys. This is source evidence for an alternative scheduling policy, not proof
of which policy the frozen baseline selected. Our capacity prefill graph still
reduces 64 rows for 22–36 live rows. Keep this non-winning graph schedule
explicit. Fewer host launches alone are not an end-to-end optimization.

The retained **actual baseline startup log** adds stronger evidence: compilation
mode NONE, graph capture sizes `[1, 2]`, maximum graph size 2, and breakable CUDA
graph enabled. Local dispatcher source returns NONE above its maximum. Thus
the matched long-enough prefills do not use that engine's full decode graph.
Do not describe the default policy as proof of piecewise capture in this run.

Both full-prefill-capture schedule variants have now been measured. Rather
than tuning their kernels, a separate, bounded follow-up tests **one** regime
policy: `CaptureDecodeCollectives`. Parallel IR selects collective-inclusive
one-row replay, but retains existing interval graphs and exact live collective
counts for prefill. All graphs and leases remain startup-bound. Alternating
ordinary and captured submissions use the same monotonically ordered effect
owner. This changes schedule, not HC or any other numerical operation. Keep
the two losing policies available explicitly for reproducibility. Only the
diagnostic `-collective-graph` option chooses the revised policy. Validation
and the new paired measurement are required before a performance claim.

## Selected-kernel and timeline evidence

The separate two-token Nsight run
`/tmp/lunaflux-model-bench-glm-trace-hc-collective-graph-20261017-v3`
selects both experimental paths. Its decode has one graph launch containing
90 collective kernel nodes, versus 91 compute graph launches in the retained
baseline. There are no whole-stream queries before the last collective enqueue.

Including sparse-layer HC names (not only the `glm_hyper_*` family), the warmed
egress traces show:

| Region | Previous | Parallel HC + bucketed graph |
|---|---:|---:|
| Prefill HC, all 90 sites | 19.897 ms / 540 calls | 5.836 ms / 450 calls |
| Decode HC, all 90 sites | 14.765 ms / 540 calls | 4.775 ms / 450 calls |
| Prefill collective kernel time | 32.999 ms | 57.371 ms |
| Decode collective kernel time | 36.543 ms | 3.980 ms |
| Decode kernel-free intervals, instrumented | 43.572 ms | 0.687 ms |

The removed 90 launches are the legally fused normalization publications. The
remaining HC kernels use the selected 256-partition tree. In contrast, routed
gate/up and down decode time is essentially unchanged: 7.230/3.530 ms versus
7.349/3.498 ms. KDA input/output projection remains 16.412/5.804 ms in the new
trace. This work did not optimize those other regions.

Do **not** convert the profiled gap/collective reductions into a promised
unprofiled speedup. The profile records every CUDA API and graph node. Changing
91 host graph submissions into one changes its instrumentation burden. The
unprofiled graph-only after-prefill total improves by just 26 ms across all six
requests, not the tens of milliseconds per decode step suggested by naive
subtraction of these traces. The trace proves selected structure and the HC
kernel gain. The unprofiled ablations decide request performance.

Raw analysis is in
`/tmp/lunaflux-glm-hc-graph-trace-egress-analysis-20261017-v4` and
`/tmp/lunaflux-glm-bulk-tiles-trace-egress-analysis-20261017-v3`.
The existing external analyzer now includes all `*hyper*` names to avoid
silently excluding sparse-layer HC from the comparison. Its regression passes.

## Final unprofiled comparison

Clean source-pinned `b2a1538b` builds on ARM and selects the revised policy in
`glm-collective-graph-20261017-v5` and `glm-hc-collective-graph-20261017-v5`.
Both ranks report 92 prepared graphs: one collective-inclusive decode graph
plus the existing 91 compute intervals used for prefill. All benchmark ranks
exit successfully and explicitly close their CUDA contexts. Graph-only
preserves all baseline token IDs. Combined preserves all HC-only token IDs.

The fixed workload is TP2/PP1, C1, input lengths 22/23/22/23/24/36, output cap
8, one excluded warmup, native capacity/history 64, no prefix reuse or
speculation. Reuse the same-day frozen vLLM run
`/tmp/lunaflux-reference-bench-vllm-glm-bulk-tiles-20261017-v1`. No reference
rebuild or payload integrity work was performed. vLLM is
`0.1.dev20051+g487ecf187`, modelopt NVFP4 on the same checkpoint, TP2/PP1,
context cap 256 and 512 MiB KV allocation. Timing boundaries remain native
resident CLI versus buffered reference HTTP. Native KV is BF16 versus the
reference's FP8 MLA path. This is a short-request comparison, not long-context,
concurrency, accuracy, or throughput-parity qualification.

| Prompt | Native output tokens: old → HC (vLLM) | Old ms | HC-only repeat 2 ms | HC + revised graph ms | vLLM ms |
|---|---:|---:|---:|---:|---:|
| Fact, 22 input | 4 → 8 (4) | 565 | 791 | 823 | 387.121 |
| Arithmetic, 23 input | 3 → 4 (4) | 483 | 512 | 517 | 392.841 |
| Chinese, 22 input | 8 → 8 (8) | 885 | 779 | 792 | 657.336 |
| JSON, 23 input | 8 → 8 (8) | 902 | 803 | 818 | 670.561 |
| Code, 24 input | 8 → 8 (8) | 902 | 812 | 823 | 680.855 |
| Retrieval, 36 input | 3 → 3 (3) | 545 | 505 | 510 | 379.882 |

Only Chinese/code/retrieval retain identical **native output IDs** across all
numerical variants. On that common cohort, total completion time is 2,332 ms
old, 2,096 ms HC-only (**10.12% less time**), 2,125 ms combined (**8.88% less**),
and 1,718.073 ms vLLM. HC-only remains **22.00% longer than vLLM**. Combined
remains **23.69% longer**. The graph-only revised policy totals 4,247 ms across
all six unchanged-output requests versus 4,282 ms old (−0.82%), so no reliable
additional graph speedup is established. The best measured variant is HC-only
with existing interval graphs. Do not add the profiled HC and gap reductions.

On all five latest output-count-matched requests, HC-only is 3.411 s versus
vLLM 2.781475 s (22.63% longer), and combined is 3.460 s (24.39% longer).
This five-request cohort differs from the old baseline's five-request cohort.
Do not subtract those headline percentages as a paired improvement. The raw
six-request combined total is almost unchanged, but it now emits five more
tokens. Reporting that as zero optimization would also be misleading.

The two prior combined capacity-prefill runs, v3/v4, are retained: totals
4.436/4.396 s with identical HC token IDs. They are slower than the revised
4.283 s schedule. Correctness of the explicit tree program is established by
its independent arithmetic oracle and GPU sanitizer controls. **model quality
is not established** by these short truncated outputs. In particular, fact,
arithmetic and JSON change token sequences. Neither the tree nor the replay
experiments are promoted to ordinary serving defaults.

Final revised runs retain at least 21.797/21.845 GiB host MemAvailable,
respectively, with zero swap and 100 GiB process/device caps. Combined process
peaks are 62,563,627,008 / 61,945,716,736 bytes. Comparisons and trace analysis
are offline `.mbtx`. Runtime replay does not hash, capture, allocate MoonBit
objects, read clocks, or render diagnostic evidence. The final mixed-path
native tests also exercise both graph and prefill cancellation. Native
ASan/UBSan and explicit reference-balance checks pass.

Final warning-denied check with the unchanged repository warning exclusions
passes. The local working-tree native suite passes **5,186/5,186**. The final
mixed-path packed-execution package passes 124/124, affected packages 155/155,
and the external trace analyzer regression passes 1/1. A name-filter invocation
mistakenly selected zero tests and was not counted. The complete package and
full suite were subsequently executed. The clean commit-pinned ARM checkpoint
build is separate evidence from the dirty local full suite. Unrelated
toolchain/TLS edits are preserved and are not included in these commits.

## Original service restored

The exact existing worker `785b9b6a03b9` and head `2bd8297b9569` restart at
21:22:06/07 CST, worker first, after both benchmark ranks release their GPUs.
By **21:30:01 CST** both are running. `/health` and `/v1/models` return 200,
advertising `GLM-5.3-Flash-EXL3`. NFS `401d9b5f3a68` remains running and was
never stopped. No task benchmark GPU owner remains. Evidence:
`/tmp/lunaflux-glm-hc-graph-restoration-20261017-v1`.

As explicitly requested, the original production configuration is restored
unchanged, not replaced by the experimental runtime. It reports
102820/102822 MiB per GPU and 9010816/11078196 KiB host MemAvailable. Like the
previous restoration, this existing production deployment is **outside** the
benchmark's 100 GiB / 16 GiB reserve envelope. Those limits and the observed
21.8 GiB floor apply to the isolated new benchmarks, not the restored service.
No deployment resizing or further GPU experiment was performed after restore.

## Follow-up: projection counterfactual and BF16 operand transport

The next authorized session temporarily stops the same two GLM containers.
NFS stays running. The finite investigation tests two hypotheses: missing
decode projection lookahead, then redundant shared-expert operand decoding.
It does not change HC numerical laws, routed NVFP4 arithmetic, or tolerances.

The installed vLLM `reference-glm-kda.py` in
`/tmp/lunaflux-glm-gap-diagnosis-20261014-v1` merges the six KDA projection
regions into `MergedColumnParallelLinear`. The local `../vlm` unquantized
GEMM dispatch delegates to `torch.nn.functional.linear`. This is evidence
about implementation, not evidence that every cuBLAS schedule is faster.
The matched 4096-by-12576 BF16 decode projection probe at
`/tmp/lunaflux-glm-decode-projection-20261017-v2` retains the actual selected
native source and launch. Its six alternating trials take roughly 0.452 ms
native versus 0.613 ms for merged cuBLAS. Four/eight-element load lookahead
does not win consistently and is **not enabled**. NCU records native 84.2%
long-scoreboard stalls versus vendor 56.2%, yet vendor is slower. Lower stall
percentage is not a speedup. This vendor probe is not a capture of the full
vLLM invocation. Requested DRAM metrics are unavailable, not zero.

The second hypothesis has a demonstrated local win. Generic BF16 shared
experts used byte-at-a-time packed decoding followed by BF16/F32/BF16
conversion, even though their physical consumer accepts eight-value vectors.
`luna_cuda_precision` now supplies aligned 128-bit BF16 transport with an
unaligned fallback, preserving finite values, signed zero and the existing
NaN/infinity clamp. No model-name branch or new numerical policy is involved:
semantic/numerical IR and physical ownership stay fixed. Only terminal
operand transport changes.

Actual old/new generated kernels and counters are retained at
`/tmp/lunaflux-glm-shared-vector-20261017-v1`. All 65,536 BF16 codes match the
scalar loader, aligned and unaligned. Complete chains at rows 0/1/3/22/64/65
are bitwise equal with preserved tails. Memcheck/full leak, racecheck and
synccheck report zero errors. Five alternating unprofiled trials show:

| Shape | Gate/up old → vector, typical ms | Down old → vector, typical ms |
| --- | --- | --- |
| 1 row | 0.039 → 0.039 | 0.0129 → 0.0129 |
| 22 rows | 0.337 → 0.231 | 0.0540 → 0.0401 |
| 64 rows | 0.344 → 0.2456 | 0.0708 → 0.0531 |

There are timing outliers in the retained raw trials. No selected-only trial
report is used. At 22 rows, NCU warp instructions fall 12,072,192→7,990,208
for gate/up and 6,699,520→4,461,568 for down. L2 read sectors stay essentially
unchanged (1,145,016→1,149,487 and 605,708→606,403). Gate/up long-scoreboard
share falls 41.37%→27.62%, but barrier share rises 6.99%→12.04% while the
kernel gets faster. This removes instruction/transport overhead, not weight
bytes or all synchronization. Component benefit is not yet a full-model gain.

Graph-level-only traces at `glm-gap-{interval,collective}-light-20261017-v1`
(under `/tmp/lunaflux-model-bench-`) verify 91 interval launches versus one
collective-inclusive decode launch. Even this lighter profiler perturbs the
interval path: measured decode spans 181.98 ms versus 72.37 ms, inconsistent
with the near-neutral unprofiled comparison. Graph-level capture cannot
attribute internal node time. Its interval decode has 82/91 graph calls
returned before GPU start. The full graph starts before its API returns.
The supposed 60–70 ms removable gap is **not an unprofiled budget**. Fresh
unprofiled full-model comparisons remain the acceptance criterion.

### Full-model propagation and first paired observations

Implementation `9e3b009e` is pushed and builds cleanly on ARM at
`/tmp/lunaflux-checkpoint-build-glm-shared-vector-20261017-v1`.
The regenerated runtime `/tmp/lunaflux-glm-expert-tp-shared-vector-20261017-v1`
contains all 126 shared-expert vector helpers per rank (42 layers, three
weights each). Execution logs select this exact new runtime/AOT. Memory plans
remain 99,738,719,500 / 101,008,132,364 bytes. No hashing is performed.
Full native tests pass **5187/5187**, affected packages 103/103, benchmark
runner 4/4, graph analyzer 1/1. Warning-denied native check uses the existing
migration exclusions. Targeted info has 563 existing warnings and zero errors.
Unrelated dirty toolchain/TLS files are not included in the commit.

Fresh old interval replay is `glm-gap-interval-run-20261017-v1`. New interval
and collective-inclusive roots are `glm-shared-vector-next-20261017-v1` and
`glm-shared-vector-next-graph-20261017-v1`, all under
`/tmp/lunaflux-model-bench-`. All six literal input and native output ID arrays
are unchanged between these runs. No new numerical policy is being accepted
through agreement with vLLM. The prior HC alternative stays experimental.

| Prompt | Old interval ms | BF16 vector interval ms | BF16 vector collective graph ms | Retained vLLM ms |
| --- | ---: | ---: | ---: | ---: |
| Fact | 775 | 780 | 817 | 387.121 |
| Arithmetic | 504 | 494 | 499 | 392.841 |
| Chinese | 784 | 771 | 781 | 657.336 |
| JSON | 812 | 784 | 799 | 670.561 |
| Code | 821 | 793 | 796 | 680.855 |
| Retrieval | 509 | 493 | 485 | 379.882 |

Native-only totals are 4205→4115 ms (2.14% less time), with TTFT sum
1693→1631 ms (3.66% less). Post-first-token sum changes 2512→2484 ms.
Component decode measurements do not establish a decode-kernel gain, and that
small whole-model movement must not be attributed solely to the loader.
The six-request vLLM total is **not equal native token work**: fact emits
8 versus 4 tokens. For the historical Chinese/code/retrieval cohort, native
2114→2057 ms versus vLLM 1718.073 ms changes the gap 23.04%→19.73%.
These remain short inputs (22–36 tokens), C1, at most eight output tokens.
They are not long-context, concurrent-serving or quality-parity results.

Collective-inclusive graph replay totals 4177 ms, 1.51% longer than new
interval replay, with the same native IDs. Its common cohort is 2062 ms,
20.02% above reference. It is not a demonstrated winner. The functional
`OrderedSubmissionPlan` intentionally preserves the ordered device effects.
Capture changes submission, not the compute/communication dependency graph.
The vLLM source's shared-expert runner has guarded auxiliary-stream overlap,
while our ordered schedule keeps those branches sequential. Source capability
does not prove that overlap was selected in the retained reference request.
Likewise, capturing the same 90 collective sites does not reduce their payload
or change their numerical reduction order. These remain distinct experiments,
not assumed percentages of the residual gap.

The earlier dual-profiler capture failed its host reserve and is retained.
The later **egress-only actual vLLM serving trace succeeded** without relaxing
the reserve. It shows shared/routed overlap, selected BF16 head sharding and
fused HC. Neither system overlaps compute with NCCL in the observed window.
Decode is 73.752 vs68.102 ms, with full exclusive-category and overlap-union
accounting. Native KDA and routed expert chains are faster in that sample.
HC/head/branch serialization lose time. It does not imply that the short
instrumented decode ratio equals the unprofiled whole-request gap.

See [executed-work and wait report](GLM_EXECUTION_WORK_AND_WAITS_2026-10-17.md)
for the new actual-source trace, SASS wait attribution, repeated old/new
full-model results (~1.99% gain. All five equal-output-count prompts still
19.90–20.55% above reference), failures, and confirmed original GLM restoration.
