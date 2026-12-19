# Functional TP2 optimization

Goal: one offline build request should generate legal plans, find useful measurements,
qualify an artifact and return the best *observed eligible* plan. A search is
allowed to keep its incumbent. There is no search, JIT, filesystem work or
profiling in a token step. The production service and the experiment baseline
are separate.

## Seven phases and acceptance

1. Recover the frozen plan. Reconstruct the exact haze2 launch flags and
   preserve the exported paired-decode preamble. Retain the full compiler input.
2. Represent legal physical choices with types. Couple layout preparation
   and its reader. Keep the order of FP32 reductions, BF16 rounding, MTP policy,
   accepted-prefix handling, checkpoint and tokenizer unchanged.
3. Estimate the exposed cost of each candidate from matched-width traces on
   both devices. Rank disjoint regions, account for fork/join and collective
   waits once. Validate by replaying whole requests, including widths chosen
   dynamically. Report step cost, steps per output and front-end amortization.
4. Build incrementally. Reuse unchanged independent translation units and
   frozen modules when inputs, numerical contract, compiler and device agree.
   Measure cold build and cache reuse separately.
5. Generate and test alternatives under an explicit offline budget. Retain
   losing evidence. Reject local wins with whole-workload regressions.
   Regression case: [isle](GLM_TP_STRIPES_2026-12-19.md) vs haze2.
6. Qualify the selected GLM plan using the same prompt bytes, seeds 17–19,
   four free tasks, two 64-token modes, zero cache hits and two timed batches
   after warmup. Require the same LF answers, stop reasons, token usage and
   decode digests. Target 92.94 ms for width three and >20 output tokens/s
   in every free round. A fixed-length probe does not count as an answer.
7. Repeat against TensorFold 1.2.2 on the same pair. Stretch goal 25–27
   tokens/s. Report native policy differences, tails, quality, misses and
   reproducibility. Keep the original deployment after the campaign.

First campaign budget: at most two new full AOT candidates on the two GB10s.
Prioritize attention based on measured critical work. Never run a hardware
trace, sanitizer or compilation during an official timed batch. No changes to
system settings or the live model policy.

## How the parts fit

```mermaid
flowchart LR
  P[Paired exporter] --> B[Region compiler]
  T[Two rank traces] --> C[Opportunity estimates]
  C --> S[Budgeted search]
  L[Typed GLM catalog] --> S
  S -->|plan and scope key| A[Site evaluator]
  A --> B
  B <--> O[Object and link cache]
  B --> V[Linked image checks]
  V --> E[Isolated request batches]
  E --> Q[Qualification]
  Q --> R[Selected recipe and digest]
  Q -->|paired probe results and decisions| S
  Q --> H[(Observations)]
  H --> S
```

The first [catalog](../kernels/glm_tp2_aot) had six binary choices.
The [complete step follow-up](GLM_COMPLETE_STEP_SEARCH.md) adds two more.
The original 64 combinations and their extensions can be lowered as a whole or by region.
Every plan carries the same paired decode policy. Each alternative on a
single axis preserves the other decisions. The DSA rewrite shares the
exponential numerator between the ordered sum and normalization. The KDA
rewrite specializes the three live rows while preserving the two FP32
accumulator chains and the original shuffle order. Their defines are off
in the frozen recipe. Ordinary serving does not import the offline command.

The [join operator](../compiler/parallel_ir/critical_path.mbt) takes the
maximum lane duration across participating ranks and adds only uncovered
service. The captured data contain inclusive intervals. Here we compare
the larger of two rank means, weighted by the number of verification steps
per window. This is a search heuristic. It cannot reconstruct the critical
path of every individual forward pass from interval means.

The [offline driver](../cmd/glm_autotune/README.md) separates pure candidate
generation and scoring from IO. Reuse is content-addressed at three levels.

| Level | Identity | Reused work |
|---|---|---|
| Compilation unit | Source, expanded input, compiler and effective unit flags | Unchanged body, DSA or KDA object |
| Link | Ordered object digests, compiler and link flags | AOT cubin |
| Observation | Deployment scope, prompt and answer fingerprints, plan and defines | Paired checks and full-client vectors |

Use one writer per cache. Object and link files have independent digest seals.
Keep the deployment scope immutable across a campaign, including the CUDA
toolchain and build mode. The trusted adapter supplies the checkpoint, site
identity, sampler and prompt file hashes. Client records verify task, phase,
mode, seed, usage, answer and finish reason. LF adds the 32-bit worker digest.
Equal prompt lengths alone cannot establish equal prompt bytes.

The first campaign only admits an improvement in both measured batches with
no fixed-output or width-three regression, all six free rounds above 20,
and exact LF answer compatibility. A miss keeps the incumbent. The selection
does not publish a production change. See the [campaign record and replay](glm_tp2_aot_2026-12-19/README.md).
