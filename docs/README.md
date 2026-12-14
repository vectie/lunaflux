# LunaFlux Documentation

Start here to locate contracts, architecture guides, engineering handoff notes, and subsystem records for LunaFlux.

## Core Documents

- [Project Overview](../README.md): high-level scope, product boundary, validation gates, and release evidence summary.
- [Chinese Overview](../README_CN.md): Chinese summary of positioning, capabilities, repository layout, and CLI commands.
- [Product Contract](PRODUCT_CONTRACT.md): owned responsibilities, trust boundary, native request and event schemas, security rules, and v1 acceptance criteria.
- [Architecture](ARCHITECTURE.md): process topology, scheduler state machine, KV page accounting, radix prefix reuse, model planning, and AOT kernel catalog design.
- [Engineering Handoff](project/HANDOFF.md): entry points, remote build and test workflow, boundary checks, and operational pitfalls.
- [Implementation Guide](../AGENTS.md): coding constraints, package boundary rules, and Mac versus Linux validation split.

## Development, Operations, and Governance

- [Development Workflow](DEVELOPMENT.md): package-local `scripts/check-local.sh` loop and tiered validation rules.
- [Operations](OPERATIONS.md): canonical digest-pinned CLI commands (`run`, `doctor`, `plan`, `bench`, `inspect-kernels`) and legacy compatibility forms.
- [Deployment](DEPLOYMENT.md): reproducible OCI build context, glibc 2.34 floor, and authority boundary.
- [Implementation Plan](PLAN.md): phase milestones, gate criteria, and completion ledger.
- [Implementation Status](STATUS.md): implemented behavior and current physical verification boundaries.
- [Architecture Decisions](DECISIONS.md): recorded design choices and structural boundaries (additional records live under `docs/decisions/`).
- [Technical-Debt Policy](DEBT_POLICY.md): file size limits, dependency rules, and debt controls.

## Performance and Compiler

- [Benchmarking Contract](BENCHMARKING.md): workload definitions, pinned baselines, and reporting rules.
- [Performance Roadmap](PERFORMANCE_ROADMAP.md): measured gaps and optimization sequence.
- [Functional Tile Compiler](FUNCTIONAL_TILE_COMPILER.md): LunaTile IR, offline specialization, and artifact admission.
- [Parallel IR](PARALLEL_IR.md): immutable memory-effect graphs and rank execution queues.
- [Streaming Workstream](STREAMING.md) and [Streaming Architecture](STREAMING_ARCHITECTURE.md): host-pinned KV payload tier and cooperative restore transitions.
- [Two-Spark Overview](TWO_SPARK.md), [Performance Guide](TWO_SPARK_PERFORMANCE_GUIDE.md), [Kernel Playbook](TWO_SPARK_KERNEL_PLAYBOOK.md), and [Performance History](TWO_SPARK_PERFORMANCE_HISTORY.md): two-node execution, kernel recipes, and verified measurements.

## Model Families and Experimental Backends

- [Model Family Support](MODEL_FAMILY_SUPPORT.md): supported architectures and capability gates.
- [Qwen3 v12 Serving](QWEN3_V12_SERVING.md): Qwen3 serving path and artifact bindings.
- [MiniCPM-V 4.7 Spark](MINICPM_V47_SPARK.md): hybrid MoE and vision execution notes.
- [DeepSeek DSpark Execution](DEEPSEEK_DSPARK_EXECUTION.md) and [DeepSeek V4 Execution](DEEPSEEK_V4_EXECUTION.md): DeepSeek checkpoint diagnostics and execution notes.
- [MiniMax H3 Execution](MINIMAX_H3_EXECUTION.md): MiniMax execution and media pipeline notes.
- [LunaChip / PBlaze3 Backend](LUNACHIP_BACKEND.md): experimental FPGA backend contract and memory preparation.

Dated campaign logs, trace analyses, and experiment reports remain in `docs/` alongside these evergreen guides, and sealed validation outputs live under `docs/evidence/`.
