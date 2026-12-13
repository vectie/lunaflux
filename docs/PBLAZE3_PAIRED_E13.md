# Paired E13 weight preparation

The complete hardware/software performance history and tradeoffs are recorded in
[LunaChip's performance journey](../../lunachip/docs/PBLAZE3_PERFORMANCE_JOURNEY.md).
The [20 tokens/s investigation](../../lunachip/docs/PBLAZE3_TWENTY_TPS.md) retains
batch-one, full-logit, bit-exact comparison and distinguishes physical bytes from
logical BF16 throughput. Preparation/admission stays outside token execution.

2026-12-06. This opt-in LunaFlux/LunaChip experiment targets weight-transfer
time in complete Qwen3-0.6B decoding. On `.191`, the accepted paired image and
coalesced programs measure **10.131312 tokens/s**, versus the fresh 9.673493
baseline, with 24 complete logits vectors byte-identical. Builds and physical
runs belong on `.191`. This is the six-trial, four-output `Hello` workload.

`PBLAZE3_PAIRED_E13=1` requires the existing context16, contiguous, subtile
and lossless-E14 options. LunaFlux aligns matrix bases to 2 KiB and scans each
existing 64..1024-row group once during preparation. Biased BF16 exponents
96..127 select E13; other groups must pass the existing E14 admission. There
is no precision reduction, rounding, silent fallback during packing, or
change to the ordered FP32 arithmetic.

Each E13 slot holds sixteen rows by 64 columns. The 1024 codes have thirteen
bits each: seven mantissa bits, sign, and five exponent bits. The slot has
1664 payload bytes and 384 zero padding bytes in a 2048-byte address interval.
The original 256-column stripe and logical response order are retained.
E14 groups retain eight-row slots with 896 payload bytes per 1024-byte interval.

An immutable prepared `PairedWeightPlan` owns sorted, disjoint group addresses,
shapes and explicit encodings. A typed-instruction pass splits existing matrix
instructions at encoding boundaries before program chunking. Two adjacent
1024-row E13 groups within one original instruction may share an N=2048
descriptor, preserving the hardware's 1024-row group geometry and cross-group
prefetch. Smaller groups and encoding boundaries remain separate. Opcode 4 flag
7 selects E13; flag 6 retains E14. Non-matrix instructions are preserved exactly.
No weight is read twice and every row keeps its original accumulation order.
The plan is shared by all token-position preparations, packing, upload and
residency identity. These operations stay outside timed token execution.

The paired image advertises CSR `0x2a8 = 0x45313331`. LunaFlux checks this
capability before execution. Its residency identity includes the distinct
`e13-e14-context16-k256-subtile64/v1` layout and deterministic encoding plan;
an old resident E144 model cannot be reused as paired bytes. Warm inference
continues to use resident weights/programs and one START per output.

The checkpoint-wide independent inverse passes all 197 matrices and
1,191,968,768 original BF16 bytes: 480 E13 groups and seven E14 groups produce
970,178,560 physical payload bytes per output, versus 1,042,972,672 before.
The packing tests cover all admitted code values, padding and rejected values;
mixed-program tests check complete matrix coverage and every retained
non-matrix instruction. Complete routed timing and physical inference pass;
all 151,936 logits per output are checked against the original reference outside
timing. Final native regression passes 5567/5567 tests. Coalescing reduces matrix
descriptors from 487 to 304 while preserving all 487 admitted groups exactly
once; the actual serialized programs expand to the same ordered operations.

At unchanged 150/300/200 MHz, the final mean is 14,659,259.583 scheduler cycles,
97.728397 ms FPGA time and 98.703902 ms end-to-end per output. Weight wait falls
from 24.517519 to 19.850093 ms. Matrix physical bandwidth is 11.592015 GB/s,
90.562614% of MIG peak; logical BF16 equivalent bandwidth is 14.242037 GB/s.
Physical utilization is lower than E144's 92.214932% because physical payload
shrinks 6.98%; it must not be confused with useful logical throughput.

The follow-up reused the resident encoded model and changed only programs.
The existing separate weight/program identities correctly uploaded the new
programs before timing, with zero timed model bytes. Timing still includes a
4096-byte FP32 embedding write, one START and a four-byte token read per output.

Implementation and shared evidence are tracked in LunaChip
`docs/PBLAZE3_WEIGHT_SUPPLY.md` and
`.191:/work/builds/pblaze3-weight-supply-20261206-a1`.
