# Offline GLM TP2 optimizer

Build with `moon build --target native --release cmd/glm_autotune`. The executable
does not change running deployments. The operator supplies an offline evaluation
adapter and a private single-writer cache. A plan id cannot supply arbitrary
compiler flags.

## Commands

| Command | Result |
|---|---|
| `plan TRACE.json REF_ID BASE_ID` | Physical opportunities and ordered candidate ids for a pair of captured timelines |
| `build ID EXPORT CACHE NVCC [--with-ptx]` | Compile an existing paired export into separately cached body, KDA and DSA objects. Link one loadable cubin and return a receipt |
| `collect PREFIX lf` or `collect PREFIX tf` | Join a serial client vector and matching service records, requiring one server record per response |
| `score ROWS.json lf` or `score ROWS.json tf` | Throughput totals, rounds, response fingerprints and stage counters |
| `replay CAMPAIGN.json` | Compare reference, baseline and candidate rows from a completed experiment |
| `tune SPEC.json CACHE ADAPTER` | Search and atomically write `CACHE/selected.json`. Budget counts only new hardware trials |

For example, run `glm_autotune plan docs/GLM_TP_STRIPES_2026-12-19.json isletap isleh`
then `glm_autotune replay docs/GLM_TP_STRIPES_2026-12-19.json`. The former reads
both devices, weighting each window by the number of three-row verification
passes. The latter must select the baseline. Absolute GPU clock origins on
different hosts are unrelated. Inclusive substage differences are priorities,
not additive speedup claims.

## Build contract

Use the native GLM exporter with the frozen run manifest copied to `plan.json`
and its kernel root set to the export directory. Preserve its header. This
backend supports identical rank exports, paired decoding, native BF16 MoE,
local combined FP32 reduction and conditional pooled MTP, maximum three rows.
The deployment owns the controller, proposal and sampling modules. Keep them
fixed over a comparison. The physical catalog currently targets sm_121a.

The exporter marks only self-contained regions. CUDA separate compilation and
device linking may change register allocation even with identical arithmetic.
The default targets `compute_121a` → `sm_121a` directly. Use `--with-ptx` to
reproduce the first Spark campaign, which also embedded virtual targets
in the intermediate objects. Each mode has a separate object and link cache.
Include this choice in the hardware experiment scope.
Check the *linked* module on both ranks. For the attention check, compile
`benchmarks/gpu_pipeline/glm_attention_matched.cu` with nvcc and `-lcuda`.
Pass the incumbent and trial cubin paths. Run Compute Sanitizer with full
leak checking separately. The optional third argument `time` emits paired
probe rows in microseconds. Use the route probe as a second check.

## Offline evaluation adapter

The executable at ADAPTER is called synchronously as `ADAPTER ID KEY` in
the caller's working directory. It is the only party with device access in
the search loop. It runs the build command, verifies artifact identity
on both ranks, checks numerics and memory, then runs a fresh unprofiled
campaign. Write progress to stderr. Return exactly one JSON object on stdout.

```json
{
  "key": "<KEY>",
  "receipt": { "plan": "<ID>", "sha256": "<linked digest>", "source": "<export digest>" },
  "ranks": [
    {"image": "<linked digest>", "exact": true, "memcheck": true},
    {"image": "<linked digest>", "exact": true, "memcheck": true}
  ],
  "rows": []
}
```

Use the full receipt and replace the empty array with `collect` output.
Optional `probe` strings per rank contain `dsa|kda ROWS HISTORY ROUND BEFORE AFTER`
lines from the paired check. The slower device determines the next isolated
experiment. Missing probes keep the initial order. A nonzero adapter exit
halts the campaign. An incomplete record never replaces a prior selection.

SPEC names the two baseline and reference **row array** files, the trace
file and ids, a nonnegative budget and an immutable scope. Paths are resolved
relative to the invocation directory. Set `scope.source` to the SHA-256 of
each shared rank source and `scope.baseline` to the frozen cubin digest.
Supply hardware, toolchain, numeric and runtime contract, and exact workload
identity. Include the worker, tokenizer, sampler, proposal, weights, device
topology and launch environment. Change scope whenever these change. The
adapter is trusted to establish these facts. The cache also binds the
incumbent output and request fingerprints and the ordered flags. A zero
budget can replay qualified records without starting hardware.

The collector expects PREFIX.log containing only per-request counters, and
PREFIX{warm,main,extra}{64,brief} directories with adjacent client .log files.
The four tasks and seeds 17 through 19 form a closed test contract. Fixed
probes stop at 64 tokens. They are excluded from answer scoring. Only LF
vectors are compared for exact answers, finish reasons, prompt/output counts
and the worker's 32-bit decode digest. This is a regression check on the
specified workload, not a proof for arbitrary prompts. TensorFold can submit
different tokens and reports TTFT on a different boundary.

## Complete generation steps

For the current search, add `"objective":{"kind":"step","max_ms":76.65}`
and set `scope.baseline_plan` to the actual incumbent recipe, for example
`packed-exp-three`. Use the SHA-256 of the incumbent cubin for
`scope.baseline`, and the new export for `scope.source`. Both fields must
match the adapter. The recipe inherits all previous winning choices.

The optimizer weights width-two and width-three observations by the live
incumbent mix, including fallback visits in the denominator. Positive
gaps can admit a joint change to short paged attention, paired KDA
arithmetic and the expert bank. The next trial removes one axis according
to the measured complete step and paired device probes. After a regression
the unprobed bank is tested before removing a probe winner. Later trials
explore neighbours of the best qualified plan. Stage times overlap.

Each step costs total request wall less prefill divided by attempts plus
single steps, pooled across the 24 measured free-length responses. Each
batch must reduce both decode wall and complete step time while improving
throughput. Exact LF output checks, the fixed-length guard and the six
round floor remain active. Three-row time is diagnostic in this mode.
The `qualified_frontier` contains candidates that pass against the original
control and remain unbeaten on the pair of step latency and free throughput.
A plan that takes fewer, slower steps can be retained without displacing
the lower-latency winner. When its neighbours are exhausted, the search
can visit neighbours of other retained recipes within the same budget.
The target reports remaining headroom even if no candidate wins. See
[the measurement record](../../docs/GLM_COMPLETE_STEP_SEARCH.md).

## Legacy search policy

The first queue targets DSA scoring and KDA output because their units
can be rebuilt independently. Positive gaps admit an experiment. If both
are available the search combines them first and uses paired probe data
to choose the next isolated trial. After these tests it ranks single changes
to the best qualified recipe by measured region gap, with prefill last.
Another win opens another neighbourhood. A visited plan is never measured
twice in the same search. Legacy specs use six of the eight axes. The
full catalog contains 256 recipes.
The search is budgeted, greedy and can miss interactions between individually
losing decisions. `plan` shows the initial queue. `tune` makes subsequent
decisions using the observations.

For a hardware-free replay from the repository root after a release build,
use a fresh writable copy of the archived observations.

```sh
tuner=$PWD/_build/native/release/build/cmd/glm_autotune/glm_autotune.exe
cd docs/glm_tp2_aot_2026-12-19
cache=$(mktemp -d)
cp observations/*.json "$cache/"
"$tuner" tune spec.json "$cache" /bin/false
```

The archived budget is zero. Verify the trial count, `cached` flags and
answer fingerprints. The result also estimates how many milliseconds must
be removed from each generation step to reach the throughput targets if
the prefill work, step count and generated text stay fixed.
