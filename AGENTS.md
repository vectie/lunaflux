# LunaFlux implementation guide

LunaFlux is a documentation-first MoonBit-native inference engine. Before
implementation, read README.mbt.md, docs/PRODUCT_CONTRACT.md,
docs/ARCHITECTURE.md, docs/PLAN.md, and docs/DEBT_POLICY.md.

## Working style

- Work from first principles: establish the real user goal, constraints, and
  success criteria before choosing an implementation. Use the existing task
  context to resolve routine choices and continue authorized work.
- Fix bugs at the root cause; do not cover symptoms with unrelated patches.
- Read `docs/project/HANDOFF.md` before each new task when it exists, and record
  newly discovered pitfalls there. Create it when there is a pitfall to record.
- Include performance cost in production design and acceptance, including
  startup, rendering, interaction latency, and build/link time where relevant.
- Use focused checks while iterating. Complete the required checks for the
  finished change; broaden or repeat testing when a failure, new change, or
  unresolved risk warrants it.

## UI/UX

- Avoid unnecessary secondary labels and descriptions; let the layout explain
  relationships and the next action.
- Every element must serve a clear user purpose. Remove slogans, decoration,
  duplicate information, and repeated status or counts.
- Show explanations for abnormal states or required actions. Put secondary
  details behind progressive disclosure, close to the work they explain.
  Keep errors, recovery actions, and consequential choices visible.
- Stay consistent with existing screens. Prefer removing or simplifying over
  adding; a local change should not trigger a whole-page redesign.
- A first-time user should understand what to click next and what will happen.
  Keep task, sources, and output connected; open related tools locally and
  provide a clear return path when navigation is necessary.
- Follow `../moonvis/docs/ICON_LANGUAGE.md`. Use this project's existing shared styles and icon
  helpers; refer to MoonDesk's
  `../moondesk/ui/rabbita-desk/styles/type-hierarchy.css` for the shared control
  hierarchy. Align typography, control heights, spacing, corners, and row/column
  baselines across pages, drawers, and dialogs.
- Use the established icon set for familiar, repeated actions, with localized
  accessible names and tooltips. Keep meaningful names and necessary form
  labels; do not make users guess an unfamiliar action from an icon.
- Localize system labels consistently in the selected language. Preserve
  actual filenames, paths, identifiers, and user-authored content.
- Give empty, loading, and error states distinct behavior with concise copy.
  Avoid duplicate empty messages, filters with nothing to filter, and actions
  that only open an empty surface.
- Verify changed layouts and interactions in the relevant UI states. When the
  task includes a packaged-app update, install the new resources and verify
  the actual app as well as the browser preview.

## Product boundary

LunaFlux owns model loading, tokenization, request scheduling, KV memory,
prefix reuse, sampling, device execution, kernel selection, and instance-level
telemetry. It is not a fleet controller, artifact registry, tenant billing
system, agent runtime, or application platform.

LunaNexa may deploy LunaFlux as an opaque, digest-pinned runtime. LunaFlux must
not import LunaNexa, MoonGate, or any other MoonSuite product.

## Language and runtime

- Write first-party control-path and execution-planning code in MoonBit,
  targeting native builds.
- No Python, PyTorch, or TVM dependency is permitted in the production runtime.
- Keep CUDA, cuBLASLt, and NCCL behind private, narrow native ABI packages.
- GPU resources require explicit deterministic release; never rely only on GC.
- Production kernel artifacts are AOT and content-addressed. Runtime JIT is not
  part of the request path.

## Structure and debt controls

- Use moon.mod and focused packages with their own moon.pkg.
- Public concrete types belong to the public package that owns them.
- internal packages must not leak concrete types through public APIs.
- The scheduler must not import HTTP, model-family, or device-backend packages.
- Model-specific branching belongs in model plan builders.
- Hardware-specific branching belongs in device and kernel catalog packages.
- Prefer files below 500 lines. Files above 800 lines require an architecture
  decision explaining why they cannot be divided.
- No global configuration object or global mutable runtime context.
- No steady-state heap allocation in the token-step scheduling path.
- Authenticate deployment, artifact, and device identity once at startup.
  Production token-step execution must not perform cryptography, filesystem
  validation, canonical evidence rendering, diagnostic host/device round trips,
  or qualification-only scans.

## Validation

The Mac workspace is for editing, reading and file transport only (user
instruction, 2026-11-20). Run builds, checks, tests and benchmarks on
`192.168.2.191`; keep active caches on its NVMe and verified recovery archives
on its archive HDD. Do not recreate local compiler caches or validation VMs.

Use the idle GB10 at `.176` for standalone CUDA microbenchmarks, Nsight
Compute counters and host/device handoff experiments. Build on `.191`.
Keep the serving pair free of standalone probes. An isolated GPU run does
not establish paired service latency. Measure each change once per shape
and report profiler collection separately.

Use targeted checks while working. At a completed phase boundary run:

~~~sh
moon info
moon fmt
moon check --target native --deny-warn
moon test --target native --deny-warn
~~~

Kernel or native-ABI changes additionally require sanitizer, deterministic
correctness, leak, and benchmark gates defined in docs/PLAN.md.

The normal developer loop is `moon fmt`, warning-denied native check, and
affected-package tests. Expensive physical, sanitizer, soak, and aggregate
release campaigns run only when their boundary changes or at a phase/release
boundary; they must not be prerequisites for unrelated edits.
