# LunaChip experimental backend

The [December 12 two-vector campaign](PBLAZE3_DUAL_VECTOR.md) reached
**12.757 tokens/s** on six short Qwen3-0.6B prompts using an overlapping
Q8_0 CPU draft. The target used BF16 weights and ordered FP32 accumulation.
The three-position frontier is experimental. Its CPU replay and isolated
array results have a [separate report](../../lunachip/docs/PBLAZE3_TRIPLE24.md).

In the 2026-12-02 campaign the opt-in E144 subtile-ready
profile with four-word instruction fetch reaches **9.674498858 tokens/s**
on `.191`, at 150/300/200 MHz, with
24 complete logits vectors byte-identical and zero timed weight uploads.
See the four-word-fetch results below. Earlier sections retain development history;
they do not describe the currently programmed board.

## Initial E141 matrix-supply experiment (historical)

`PBLAZE3_LOSSLESS_E14=1` opts into an exact weight-memory encoding for the
existing ordered BF16/FP32 matrix engine. Startup packs 512 BF16 weights into
896 bytes of each original 1024-byte slot; row pitch and matrix addresses stay
unchanged. The hardware must expose `E141` (`0x45313431`) at CSR `0x2a8` before
upload or residency reuse. Opcode 4 flag 2 selects encoded rows; raw mode remains
the default. Every original exponent must be 80..143, otherwise packing fails.
All signs and mantissas are retained; there is no quantization or arithmetic
reordering. Encoded shapes require 1 KiB alignment, rows divisible by 64 and
1024/2048/3072 columns.

The residency weight digest includes this encoding, preventing raw/encoded
reuse collisions. The tied embedding/output matrix is encoded, so this mode
uses the existing 4096-byte host FP32 embedding input and disables raw indirect
BF16 embedding reads. This host cost remains part of token timing. Norm vectors
and their FP32 expansions stay raw. Packing, capability checks and hashes are
startup work, outside the token hot path.

`lunachip_qwen e14-proof MODEL_ROOT QUALIFIED_MANIFEST FRESH_RECEIPT` is an
explicit offline qualification command. It applies the production packer to
every matrix and independently restores every original word. The first scan
passes all 197 matrices / 1,191,968,768 original bytes. Physical matrix payload
is 1,042,972,672 bytes/token (12.5% less); report this separately from logical
bytes. This is not a tokens/s result. The qualified baseline below is unchanged.

## 2026-11-21 physical qualification

The PBlaze3 PCIe path is qualified with the existing aligned BF16 layout,
resident programs, one START per output and optional fused SwiGLU lowering
(`PBLAZE3_FUSED_SWIGLU=1`). The adapter must verify the `SWG1` capability
(`0x53574731` at CSR `0x2a4`) before installing the fused program. This profile
preserves separately rounded FP32 intermediates and original reduction order.

With LunaChip's new two-cycle ordered scalar feedback, the unchanged LunaFlux
program measures **7.202448 tokens/s**, **16252304.458 FPGA cycles/output**,
at 120 MHz scheduler / 300 MHz MAC / 200 MHz MIG, 64 lanes and 1 KiB bursts.
The fresh paired previous image measures 6.922703 tokens/s and 16828535.917
cycles/output. Actual program shapes predict exactly 576384 fewer scalar
cycles; physical counters confirm that saving. No additional lowering or
numerical-profile change is needed for this hardware schedule.

Both variants run 24 headline outputs and 12 separate diagnostic outputs for
`Hello`, four positions including the first prefill output, batch one. All 72
full 151936-word FP32 logit vectors match the original reference byte for byte.
Weights/programs stay resident, timed weight upload is zero, and reference
execution/full-logit reads remain outside timing. Matrix bandwidth stays
10.872 GB/s (84.938% of the 12.8 GB/s MIG peak); wall-time weight utilization
improves from 64.466% to 67.071%. The target of 10 tokens/s remains open.

LunaChip owns the physical source, timing, simulation and bitstream evidence:
`artifacts/pblaze3-ready-20261121-a1/summary-v1.json`, SHA-256
`06d16b6ce6f53c9fd88fc2f7e51ae5decef675b044cb8d36c1e355ebd1b49f4a`.
This is the 2026-11-21 short-context PCIe result. Older pending-PCIe and JTAG
numbers below are historical; long-context/production-serving qualification
is not implied. The two products still communicate through the published
device contract without importing each other's implementation.

## Backend contract and development history

On PBlaze3 images with the 1 KiB row reader, set
`PBLAZE3_ALIGN_MATRIX_1K=1` for model preparation and subsequent runs.
LunaFlux places each BF16 matrix on a 1 KiB boundary. It uploads the
original tensor bytes and includes the destination addresses in the
resident-weight identity. Switching between this layout and the compact
layout requires a fresh resident installation. Both use the same checkpoint.

2026-10-29. This backend consumes the published PBlaze3 device contract over
serialized data. It does not import LunaChip, invoke CUDA, or install a serving
backend implicitly. LunaFlux owns model loading, tokenizer, KV ownership,
token scheduling and sampling. LunaChip owns the reference compute design,
device ABI and hardware/simulator evidence.

The first target is Qwen3-0.6B, batch one, 2048 total tokens, BF16 row-major
matrix storage and FP32 activations/KV. Existing Qwen3 metadata supplies model
geometry and source-tensor ordinals. Its BF16 CUDA operation schema is **not**
the FPGA numerical contract: ordered FP32 multiply/add and approximate
nonlinear functions have their own profile. The existing Qwen3 spec remains
unchanged. No global relaxation of its BF16 KV contract is permitted.

Preparation allocates the tied embedding once, all 28 layers, normalization
copies, per-layer K/V, reusable workspace and a reserve. Every region is checked
against the 2 GiB aperture with wide arithmetic. Model association labels are
consumed as labels. No whole-checkpoint hashing is added. Tensor transfer must
reuse the existing Qwen3 weight binder and bounded tensor ranges.

The first compiler slice accepts validated LunaTile programs containing whole
contiguous one-dimensional FP32 copies and elementwise add/multiply. Register
tensors map to disjoint scratch ranges, global operands require explicit DDR
bindings, and uninitialized reads are rejected. Unsupported precision,
MMA/reduction/pipeline operations, loops other than one singleton iteration,
and partial views fail explicitly.
There is no CUDA or CPU fallback. This intentionally avoids promising a
numerical order for generic reductions that the source language has not fixed.
Programs split at 2047 operations plus HALT, preserving scratch across launches.

Only experimental startup/offline preparation and diagnostic execution are
admitted. The follow-up below implements full-model Qwen lowering and DDR
attention, with independent host logits/token agreement and two-position
physical full-model generation. Long-context physical validation and real
PCIe execution remain open gates. The memory layout does not make the
existing production BF16 executor compatible with this target. Reusable launch
tracking is transport-neutral. Real I/O must enforce bounded completion and
exclusive device ownership. Uncertain START/timeout requires recovery, never
automatic retry.

Validation covers contract/version/capacity rejection, complete model layout,
tied storage, final-context KV addresses, capacity exhaustion, actual descriptor
bytes, splitting, unsupported LunaTile cases, and stale/failed launches.
A serialized LunaFlux fixture is executed by LunaChip's existing LunaWave
core/controller/AXI bench. This is digital integration evidence. Whole-model
numerical qualification and physical execution remain separate.

## Implemented preparation and validation

- `device/lunachip`: strict serialized ABI admission, checked copy/add/multiply/
  load/store and BF16 GEMV descriptors, immutable HALT-terminated chunks and exclusive launch
  receipt tracking. The transport must read the sequence around each status
  snapshot and invalidate its owner after timeout or uncertain START.
- `compiler/lunachip_tile`: lowers the admitted LunaTile subset directly from
  read-only canonical views. No serialized CUDA source or LunaChip IR is parsed.
- `model/qwen3_lunachip`: complete 310-tensor placement derived from existing
  Qwen3 metadata. Source BF16 weights occupy 1,192,099,840 bytes (1136.875 MiB),
  FP32 normalization copies 262,144 bytes, FP32 KV 469,762,048 bytes (448 MiB).
  With 64 MiB workspace and 64 MiB reserve, 351,141,888 bytes (334.875 MiB)
  remain. The full-Qwen diagnostic plan uses 615936 bytes of workspace.
  The 64 MiB reservation leaves room for future admitted plans.
- `integration/lunachip_qwen`: joins the existing validated Qwen safetensors
  binder to destination regions. Streaming chunks are at most 1 MiB and retain
  whole BF16 elements. Source offsets are relative to the safetensors payload.
  Add the inspected header/data start when issuing file reads. Norm expansion
  writes FP32 copies at the separate destination, with twice the source offset.
- `cmd/lunachip_prepare`: consumes the actual Qwen config and a supplied model
  association label, emits a JSON placement plan and opens no device.
- `cmd/lunachip_fixture`: developer-only compiler fixture export for LunaChip's
  digital integration bench. It is not part of the serving runtime.

From the two sibling checkouts:

```sh
cd /Users/kq/Workspace/lunachip
moon run --target native cmd/pblaze3 -- contract > /tmp/pblaze3-contract.json
cd /Users/kq/Workspace/lunaflux
moon run --target native cmd/lunachip_prepare -- /tmp/pblaze3-contract.json /absolute/model/config.json MODEL_ASSOCIATION_LABEL_64_HEX
moon run --target native cmd/lunachip_fixture -- /tmp/pblaze3-contract.json > /tmp/pblaze3-lunatile.json
cd /Users/kq/Workspace/lunachip
moon run --target native cmd/pblaze3_adapter -- /tmp/pblaze3-lunatile.json
```

Use fresh output paths when retaining a run. The actual Qwen config used in the
2026-10-29 preparation is the existing pinned source config in the LunaChip
checkout. Its existing config identity was supplied as an association label.
The command does not authenticate checkpoint contents.

The cross-repository fixture passed in LunaWave: six actual descriptors,
1050 clock edges, eight AXI read beats, four write beats, four bit-exact FP32
outputs and two untouched neighboring words. It loads at the end of the
2 GiB aperture and writes at an address offset within a 16-byte AXI beat,
with seeded backpressure. This does not execute Qwen layers or model generation.
The same exported canonical RTL and stimulus pass strict lint and replay under
the repository-pinned Verilator 5.050: every output row at all 1050 edges is
byte-identical. The 10 adapter/placement tests, 148 existing LunaTile tests and
12 LunaChip host tests pass (170 total).

Full strict native checks currently encounter pre-existing MoonBit migration
warnings in LunaFlux dependencies. Targeted validation uses the repository's
existing migration exclusions `-20-25-29-35-79-92`. They do not authorize ignoring
new adapter warnings. The LunaChip side is checked without those exclusions.
The complete LunaFlux native check passes with those existing exclusions.
This preparation is not a completed Phase 8 or production release gate. The
entire test suites, physical inference and model numerical gates are not claimed.

## BF16 GEMV integration, 2026-10-29

`compiler/lunachip_tile.OrderedBf16Gemv::new(weights~, activation~, output~)`
accepts existing LunaTile tensor views with explicit mixed-precision semantics.
Weights are contiguous global BF16 `[N,K]`, activations global FP32 `[K]`,
output global FP32 `[N]`. `N` is 1–4096, `K` is 64–4096 and divisible by 64.
Weights require 128-byte alignment. Vectors require 4-byte alignment. Offsets
are bytes added to the caller's allocation base. All three resolved ranges
must be disjoint and contained in the 2 GiB aperture. Transposes, packed
stripes, noncontiguous layouts, negative offsets and implicit dtype conversion
are rejected. Raw view constructors are not assumed to validate these facts.

`operation.lower(device, bindings)` returns immutable LOAD/opcode-4/STORE/HALT
bytes. Scratch input begins at word 0 and output at 4096, so all admitted shapes
are disjoint. Arithmetic is BF16→FP32 exact expansion, separately rounded RNE
FP32 multiply, then increasing-K FP32 addition from +0. It is not FMA and does
not round activations or KV to BF16. See ADR-0020 for the generic MMA boundary.

`integration/lunachip_qwen.prepare_projection(device, layout, ordinal,
first_row, rows, activation_address, output_address)` selects a row tile from
the existing Qwen matrix allocation. Both vectors must fit inside workspace.
Weights, normalization copies, KV and reserve cannot be used as its output.
Ordinal zero reuses the tied embedding/output matrix, including vocabulary
tail tiles. Preparation does not upload a checkpoint or execute a whole layer.

The developer fixture command accepts a `bf16` argument:

```sh
moon run --target native cmd/lunachip_fixture -- /tmp/pblaze3-contract.json bf16
```

It exports 16×128 parallel and 3×64 scalar GEMV programs, BF16 weight bytes,
FP32 activations and independent ordered host results. Cases distinguish
non-fused rounding, ordered cancellation and accidental BF16 activation
rounding, and cover BF16 subnormals, infinities, NaNs and upper DDR addresses.
The LunaChip adapter bench replays these descriptors against actual canonical
hardware IR with seeded AXI backpressure. Digital evidence and results are
recorded in the sibling LunaChip BF16 evidence directory. Physical inference
is still unqualified.

The associated LunaFlux audit found and fixed a generic CUDA reduction defect:
`Maximum` used `-FLT_MAX` as its initial value, changing an all-`-Inf` input
to a finite answer. It now emits `-INFINITY`. A source regression fails before
the fix and passes after. The existing generic MMA contract remains unchanged.
This is a focused audit of this integration's dependencies, not a certification
of all LunaFlux numerical paths or a new physical CUDA qualification.

The BF16 fixture passed the actual LunaWave composition: seven descriptors,
6779 clock edges, 472 AXI read beats, 19 write beats, 19 bit-exact FP32 results
and four preserved guard words. Pinned Verilator 5.050 passed strict lint,
build and replay, matching every output port at every edge. The 16 adapter,
19 LunaTile IR, two Qwen spec, ten Qwen weight-binding and 12 LunaChip host
tests pass (59 distinct tests). These targeted tests include compilation of
row tiles for all 197 Qwen matrices and the tied vocabulary's final row.
The LunaChip native check passes without warning exclusions. The LunaFlux
native check passes with the existing migration exclusions documented above.
No new warnings were found in the new BF16 implementation/test files.

## Full Qwen diagnostic follow-up (2026-10-29)

`prepare_decode_step(device, layout, position)` now emits all 28 layers and the
final RMSNorm/tied output head. It supports the full 2048-token layout with
DDR-backed FP32 KV. Each layer's descriptors split into HALT-terminated chunks
while scratch ownership persists. Attention scores use bounded key tiles.
Value accumulation retains original position order instead of adding tile sums.

`cmd/lunachip_qwen` accepts `prepare`, `simulate`, and `physical`, followed by
contract path, model directory, a 64-hex association label, fresh output
directory, raw prompt and generated-token limit. Physical mode adds an SSH
loopback endpoint and a combined operator-qualification JSON fixture to the
separately qualified vendor JTAG bridge. Model files
are `config.json`, `tokenizer.json`, and `model.safetensors`. The physical mode
checks the device contract and source header, verifies every uploaded tensor
range by actual DDR readback, executes the prepared programs in order, and
compares full physical logits with both an ISA interpreter and independent
Qwen equations. Before model upload it verifies 42 exact physical operator
results, 18 guards and a cross-page asymmetric transport pattern. It never
substitutes the reference for device operations. Terminal token IDs 151645
and 151643 stop greedy generation.

Real checkpoint software qualification used official Qwen/Qwen3-0.6B revision
`c1899de289a04d12100db370d81485cdf75e47ca`. `Hello` produced ` Answer!`. The
five-token prompt `The capital of France is` produced ` Paris.`. All eight
evaluated positions matched greedy token choices across all 151936 logits.
The largest observed absolute logit difference was 0.00009071826934814453.
The independent reference uses libm nonlinearities and ordered FP32 products/
sums. The descriptor interpreter uses the published FPGA approximations.
These two runs are host results. A subsequent physical run completed on
2026-10-30 00:11 Asia/Shanghai through JTAG with `Hello` → ` Answer!`:
all 1,192,099,840 selected BF16 weight bytes passed DDR readback, and both
151936-word physical logit vectors match the ISA interpreter exactly. The
independent reference chooses the same tokens, with the same errors as the
`Hello` host run. All 28 layers, normalization, attention, softmax, SiLU,
residuals and tied output head execute on FPGA. The host owns tokenization,
embedding lookup, RoPE input constants and greedy sampling. This is a complete
prefill position plus a KV-backed decode, not long-context or serving admission.

The diagnostic executable's allocations, source reads, polling, and reference
checks are outside production serving claims. The CLI limits runs to 64 total
tokens / 16 generated tokens. See ADR-0021 and the sibling LunaChip
`docs/PBLAZE3_FULL_QWEN.md` for physical acceptance status and retained evidence.

Host coverage includes 19 adapter/placement/complete-plan tests and five
diagnostic tests. The latter exercise stale/malformed replies, exact byte order,
nonfinite logits/EOS handling, and a 607744-byte full-vocabulary read whose
ASCII response is split into odd-sized fragments. The mock uses a linear
string builder: the dependency's generic hexadecimal helper prepends immutable
strings and blocks the test scheduler on megabyte fixtures. The actual vendor
bridge uses Tcl's binary encoder. This finding does not change the qualified
physical client's receive path or its running executable.

Resident performance preparation (2026-10-30): `cmd/lunachip_qwen benchmark`
uses the optional LunaChip controller capability at `0x90`. All prepared
programs are uploaded once into a disjoint tail of the workspace DDR region.
Each launch sets the DDR base/count and the FPGA stages its own instruction
RAM. No weights or descriptor bytes are uploaded in a timed token step.
The vendor bridge only implements checked transport/launch/wait/snapshot.
LunaFlux retains all model planning, token ordering, KV ownership and sampling.

After one warm-up, three trials use a monotonic timer. Each token retains the
accepted START sequence, full 64-bit core cycle count, loader cycle count and
transport request bounds. Timed work includes embedding/RoPE input transfer,
launch/polling, all FPGA computation, full 151936-logit readback and greedy
sampling. Evidence writes and every ISA/equation reference operation happen
after all trials finish. Full logits and token histories must agree across
trials and with the references before a benchmark PASS is published. This is
a diagnostic JTAG benchmark, not production allocation/latency admission.
The new LunaChip bitstream was generated with positive setup/hold/pulse timing
on 2026-10-30. The user requested ending this phase before board programming.
Physical performance and 30 MHz TCK qualification therefore remain pending.
No new tokens/s result is claimed. The Linux release client is built and its
seven targeted tests pass. Keep the subsequent physical run in fresh evidence.

The November 10 `benchmark-fast` mode uses the FPGA's streaming FP32 argmax,
packs layer programs into instruction windows and preloads per-position RoPE
constants. It arms the output range, writes the input embedding, dispatches
the windows and reads the selected token. Full per-position logits remain in
disjoint DDR slots until the trial's timer stops. The host then reads the
vectors and checks them against the ISA and equation reference after all three
trials. Run `simulate-fast` to execute the same packed descriptors offline.
The legacy `benchmark` mode supports the October resident image.

On November 11, `benchmark-fast` completed three physical batch-one trials
using 30 MHz JTAG and the 25 MHz PBlaze3 core. Starting from raw `Hello`,
each trial emitted four tokens. End-to-end generation measured 12 tokens in
658.930111 s (0.01821134 tokens/s). Decode after the first token measured
9 tokens in 495.341000 s (0.01816930 tokens/s). The transport trace confirmed
zero timed weight or program uploads. All three trials' full logit vectors
matched the ISA replay byte for byte at all four positions. Reference execution
and full logit reads occurred outside the timers. Per-token cycles and raw
results are in the LunaChip campaign `artifacts/pblaze3-fast-physical-20261111-a1`.

With the 256-bit streaming PBlaze3 image the same LunaFlux executable and
checkpoint produced the same twelve full logit vectors byte for byte. The
three four-token trials took 54.412 s in total, or **0.22054 tokens/s**.
Decode after the first token reached **0.21481 tokens/s**. The client uses
the same device contract, durable program addresses and out-of-timer reference
checks. The physical counters measured 91,916,158 core cycles per output on
average, plus 5,791,245 instruction-loader cycles. The comparison and all
twelve samples are in the LunaChip campaign
`artifacts/pblaze3-bandwidth-20261111-a1`.

The 40 MHz vector image generated twelve tokens in **33.55468 s**
(0.35763 tokens/s), with 0.34696 tokens/s for the nine decode positions.
The same row-major checkpoint on the 25 MHz vector image took 46.61533 s
(0.25743 tokens/s). Both used a 30 MHz JTAG cable. The transport handshake
returns the routed core frequency for the 40 MHz image. A legacy scalar
reply denotes the 25 MHz image. `benchmark-fast` also accepts an optional
final argument pointing to `diagnostic-routed.txt` to verify the core,
instruction loader and AXI clock against the bridge. The clock conversion
and reference checks run outside the timed generation loop. The complete
physical comparison is in the LunaChip campaign
`artifacts/pblaze3-weight-clock40-20261111-a1/comparison.json`.

## FPGA-driven resident segment dispatch

`lunachip_qwen benchmark-chain` accepts the same arguments as
`benchmark-fast`. It checks the chain capability and packs each position's
resident ranges into one base/count command. The descriptor bytes, constants,
embedding updates, persistent KV and four-byte argmax read use the existing
fast plan. The 64-lane hardware stages each 2,048-descriptor segment and
executes its HALT before loading the next segment. LunaFlux checks the accepted
generation, total retired instructions, completed segments and cycle totals.

The device-owned `LaunchOwner` recognizes two exact resident counter contracts:
direct launch has `elapsed = core + loader + segments`; registered launch with
statistics retirement has `elapsed = core + loader + 2 * segments + 1`.
The first completed qualification/warm-up locks the contract for that connection.
Subsequent launches reject an unknown or changed contract, malformed segment
count and counter overflow. `resident_chain_timing` records the detected mode.
All controller overhead remains in the raw elapsed measurement; the client does
not subtract added pipeline cycles or add a diagnostic transaction during timing.
This compatibility change alone makes no physical frequency or speed claim.

The paired benchmark uploads the model and programs once. The same routed
image first runs the segmented control and then the chain, with independent
warm-ups and three timed trials per mode. Each trial reads all logits after its
timer stops. The client compares both modes byte for byte, replays the ISA,
and runs the independent equation reference. A sample's dispatch overhead is
its dispatch duration minus the clock-derived core and loader time.

PBlaze3 PBR1 benchmark: `lunachip_qwen benchmark-program-bursts` accepts the
same arguments as `benchmark-chain`. It runs both modes on one routed image
and one resident upload. Each mode does one warm-up followed by three trials,
one CHN1 START per generated token. The five loader-counter deltas are taken
outside timing. The paired control must match every candidate FP32 logit
before the independent model validation. Earlier CHN1 images retain the
`benchmark-chain` entry point. After the timed comparison and independent
validation, the PBR1 client records the same four positions by individual
segment in `prefetch-segments.json`, checking the split run's logits against
the chained run. The qualified 40 MHz board averaged 1.43371 tokens/s and
302,161 loader cycles per output (same-image scalar: 1.17269 and 6,094,121).

## PBlaze3 resident inference across client processes

On a continuously powered board, start the JTAG bridge in `attach` mode. Use `generate-warm` for ordinary generation and `benchmark-warm` for repeated timed generation with post-timing logit validation. Both accept the same arguments as `generate-resident`. Each checks the DDR health latch and cached model identity before its first board write. A missing or different model ends the request immediately. Use `generate-resident` to allow a cold weight upload. Reprogramming the FPGA clears the residency latch.

On the SFU1 image the warm benchmark runs one warm-up and three trials with burst program loads, streaming unary operations and one START per output. The updated JTAG bridge measured 1.734 tokens/s for the raw prompt `Hello` and four outputs, compared with 1.639 tokens/s using the earlier bridge on the same image. The LunaChip campaign `artifacts/pblaze3-warm-dispatch-20261115-a1/RUN.md` has the installed Linux paths and invocation.

For a fresh prompt on the SFU1 image, use `lunachip_qwen generate-resident CONTRACT MODEL_ROOT ASSOCIATION_LABEL_64_HEX NEW_OUTPUT PROMPT NEW_TOKENS LOOPBACK_ENDPOINT QUALIFICATION_JSON [ROUTED_CLOCK_REPORT]`. The bridge accepts `program` for the initial configuration and `attach` to reopen the programmed board. Start one bridge per client. Use an exclusive connection and a fresh output directory. The client runs one greedy generation and writes the text, token IDs and timings to `generation.json`. It downloads the selected token word at each position. Provide the conversation prefix for a new process to reconstruct its KV state. The current diagnostic accepts up to 64 total prompt and requested output tokens, including at most 16 new tokens per call.

`residency.json` records the actual checkpoint SHA-256, weight and program cache decisions, uploaded BF16 payload bytes, weight readback bytes and cold-upload time. The client and bridge hash their local checkpoint files. A warm attach reads the small board identity record. A new prompt with the same shape reuses the program bytes. A changed context layout may require a new program upload. The cold path uses write-only BF16 checkpoint transfers by default. Set `PBLAZE3_VERIFY_WEIGHTS=1` to request full BF16 readback on a cold upload. Program and expanded-norm writes retain their ordinary checked transfers. The benchmark entry point `benchmark-stream-unary` uses the same residency protocol and checks all logits after timing. Both modes assume exclusive board ownership. Clear the residency latch before using an external writer that accesses cached ranges.
## Ordered Qwen decode programs for PBlaze3

The Qwen3-0.6B adapter joins physically adjacent query, key and value weights into one 4,096-row BF16 matrix instruction. Each row retains its original FP32 accumulation order and scratch destination. The ISA simulator resolves the same consecutive DDR range across the three source tensors even when their safetensors file offsets differ.

The first decoder layer builds the position's cosine and signed-sine tables in retained scratch above the historical-key tile. One pair of FP32 vector multiplications prepares all 24 heads for RoPE. Independent RMSNorm scales share contiguous scratch slots, while each head still reduces its own 128 values in order. For attention, complete pairs of query heads share a 4,096-word score area. The tile fits all sixteen heads at contexts up to 256 and one pair at context 2,048. Each head retains its own maximum, ordered sum and normalization factor. The output logits use the same FP32 format and vocabulary order.

## Qualified four-word instruction fetch (2026-12-02 campaign)

`PreparedProgram::descriptor_fetch_plan()` retains the actual non-HALT and
boundary-HALT counts during preparation and concatenation. The diagnostic
manifest records 48 scalar-fetch edges or 13 four-bank-fetch edges per
descriptor; these costs exclude decode, execution and DDR program loading.
Access is constant-time and introduces no timed descriptor scan. It is a
schedule estimate, not hardware capability admission or measured speedup.
The optional LunaChip fetch change preserves program bytes, constants,
E144 weight layout and resident identity. The newly built client on the old
image measures 9.440793268 tokens/s; the new image measures 9.674498858 with
15,358,462.291667 cycles/output, versus 15,700,936.166667. All 24 complete
151,936-word logits vectors match the same physical reference. Timed upload
is zero, and checks remain outside timing. Descriptor counters confirm exactly
347,593.75 fewer cycles/output (2.317292 ms), with total FPGA savings of
2.283159 ms. Matrix/wall useful weight bandwidth is 92.213881%/78.829984%
of 12.8 GB/s. The measured host budget still needs 3.364527 ms/output removed
to reach 10 tokens/s. This is six four-output `Hello` trials, not an
arbitrary-context serving claim. Qualification and physical results belong to
LunaChip `docs/PBLAZE3_PROGRAM_FETCH4.md` and campaign
`.191:/work/builds/pblaze3-program-fetch4-20261202-a1`.

## Experimental E144 partial-stripe readiness (2026-12-02)

`PBLAZE3_SUBTILE_WEIGHTS=1` together with `PBLAZE3_CONTIGUOUS_WEIGHTS=1`
selects flag 6/capability E144 and layout `e14-context16-k256-subtile64/v1`.
This profile is physically qualified; E143 supplies the retained
9.149921248 tokens/s baseline. The E144 `e144-proof` command checks complete
model packing against every original BF16 word before deployment.

Each 896-byte E14 payload now stores eight rows by 64 columns. LunaChip can
start a ready 64-column segment while later segments arrive, retaining the
original 256-column accumulation/retirement boundary and exact operation
order. The full plan changes only matrix flag 5 to 6; constants, STORE plans,
row-write plans and physical weight traffic are unchanged. Cold deployment
requires an E144 operator fixture and fresh packed weights; the new resident
identity prevents accidentally reusing the E143 layout. Warm runs continue
to reuse weights and programs with one START per output.

Final `.191` results: **9.451028764 tokens/s (+3.290821%)**, 105.808587 ms host
time and 15,701,049.458 FPGA cycles/output. Exclusive weight wait decreases
28.170586 to 24.484046 ms; matrix time decreases 92.014482 to 88.329847 ms.
All 24 complete 151,936-entry logits vectors match the original reference
byte-for-byte outside timing, with zero timed weight uploads. Matrix useful
physical weight bandwidth rises 88.553713% to 92.247686%; whole-output useful
bandwidth rises 74.555608% to 77.009099% of the unchanged 12.8 GB/s MIG peak.
These are useful-payload rates, not total bus occupancy. The workload remains
six four-output `Hello` trials, not a long-context performance guarantee.

Fresh native gates pass 5,563 LunaFlux and 1,485 LunaChip tests; complete-model
BF16 inverse, pinned RTL replay/synthesis and vendor simulation pass. Physical
setup/hold are +0.003/+0.015 ns with independent reopening, reset and CDC
checks. The new board/model/operator-fixture identities prevent E143 residency
reuse. The board remains on E144 with weights/programs resident. Another
5.808587 ms/output is needed for 10 tokens/s. Evidence is in LunaChip
`docs/PBLAZE3_SUBTILE_READY.md` and
`.191:/work/builds/pblaze3-subtile-ready-20261202-a1/candidate-run-v2`.

## Experimental E143 contiguous stripes (2026-12-02)

`PBLAZE3_CONTIGUOUS_WEIGHTS=1` selects the optional contiguous 256-column
stripe layout with `PBLAZE3_CONTEXT16=1`. LunaFlux emits matrix flag 5, checks
CSR `0x2a8 == 0x45313433`, and uses resident identity
`e14-context16-k256-contiguous/v1`. Cold packing changes slot addresses only;
each paired-row slot still contains 896 bytes of exact E14 data followed by
128 zero bytes. It must not reuse an E142 resident image. All FP32 accumulation
and BF16 values retain their original order and representation.

This remains an opt-in experimental backend. Complete timing, numerical and
board gates now pass, with 9.149921248 tokens/s measured in the final E143
section below and LunaChip's `docs/PBLAZE3_CONTIGUOUS_WEIGHTS.md`. This does not
establish a general serving or long-context throughput guarantee.

## Experimental E142 paired layout (2026-11-29)

`PBLAZE3_CONTEXT16=1` together with `PBLAZE3_LOSSLESS_E14=1` selects
sixteen row contexts and 256-column stripes. This requires hardware capability
`0x45313432` at CSR `0x2a8`; matrix descriptors carry flag 4. The E141 profile
and its flag 2 remain separate. The client checks capability before upload or
execution and includes `e14-context16-k256-pair-half/v1` in resident identity,
preventing reuse of a model packed for the old layout.

`pack_context16_group` packs G=gcd(N,1024) rows within each at-most-4096-row
descriptor. For row r and column c, H=K/2, the physical row is
`r/2 + (c>=H ? G/2 : 0)` and its column is
`((c%H)/256)*512 + (r%2)*256 + c%256`. Each physical 1 KiB slot contains the
existing 896-byte exact E14 payload and 128-byte padding. A slot supplies two
logical 256-column row pieces and is fetched once. The 384-row vocabulary
tail uses three groups of 128. Packing occurs only during cold preparation;
the original checkpoint is immutable, and token timing contains no packing.

All products and FP32 additions keep their original rounding and per-row
column order. `lunachip_qwen e142-proof MODEL_ROOT FRESH_RECEIPT` verifies all
197 deployed matrices against the checkpoint using an independent inverse
mapping and decoder. The tied output projection uses the embedding tensor;
the redundant checkpoint `lm_head.weight` is not uploaded. Raw indirect BF16
embedding loads remain disabled for encoded weights; the existing host input
path expands the selected embedding outside the matrix layout.

The full-model roundtrip, native adapter tests, physical timing and complete
Qwen3-0.6B board validation pass. At scheduler/array/MIG clocks of 120/300/200 MHz,
the E142 image measures 7.701714369 tokens/s (129.841221 ms/output), versus the
historical 7.764794490 tokens/s baseline: 0.8124% slower. All 24 complete vectors
of 151936 FP32 logits match bit-for-bit, with zero timed model upload and one
start per output. Matrix payload bandwidth is 10.464243 GB/s, or 81.751895% of
the 12.8 GB/s MIG peak. Weight-wait time rises from 15.106717 to 17.012205 ms;
this experiment is not promoted as a speedup or made the default profile.

The bitstream is `f752fa010c1e69828c5772d06ebfcd0b3294887fbf182571369ea088a1944a47`.
Detailed gates, cycle attribution and recovery paths are recorded in LunaChip's
`docs/PBLAZE3_CONTEXT16_K256.md`, campaign
`.191:/work/builds/pblaze3-context16-20261129-a1`. The actual board is left on
the qualified E142 image with the model and programs resident at that campaign's completion.

### Four-way elementwise preparation — 2026-12-01

`PreparedProgram` now retains a `VectorIssuePlan` computed once from validated
instructions, and concatenation adds the retained counts. The diagnostic manifest
records these plans per layer. This adds no descriptor scan to a token step and
does not alter instruction or constant bytes. The plan counts independent vector
issues; ordered reductions and fused SWG1 remain separate. It describes eligibility,
not a detected hardware capability or measured speed.

LunaChip's opt-in four-lane profile partitions each scratch operand copy into four
8192-word banks. Four-word-aligned source/destination spans and counts can execute
four elements per edge; array second operands must also be aligned. Broadcast
scalars may be unaligned but must remain outside the output span. Noneligible
descriptors retain scalar execution, with unchanged arithmetic rounding and alias
semantics. Source plan checks and hardware predicates agree on these conditions.

For all five prepared Qwen3-0.6B positions, program and constant bytes match the
accepted 150 MHz credit20 baseline. The four measured positions contain 900640
eligible independent vector elements per output, all four-way aligned: predicted
issue edges fall to 225160. This is a 4.5032 ms issue-time ceiling at 150 MHz,
before physical timing and measured total latency; it is not a 10 tokens/s claim.
The accepted board result is **8.371356 tokens/s**, versus 8.077595 for the
baseline, with FPGA cycles/output falling 17885368.542→17209816.875. Measured
stream issue falls 7.925547→3.422347 ms: exactly the planned 4.5032 ms saving.
Store staging remains 2.790400 ms and ordered reductions are unchanged. All
24 measured full 151936-entry FP32 logits arrays are byte-identical to the
accepted reference; timed weight uploads are zero. The same Hello/four-output
workload includes first-output one-token prefill, so this is not a general
long-context throughput claim.

Full phases pass 5558 LunaFlux and 1478 LunaChip tests. The image passes full
route, setup +0.036 ns / hold +0.015 ns and an independently reopened audit,
including equivalence of one Vivado-generated internal-reset replica. Follow
LunaChip `docs/PBLAZE3_VECTOR4.md` and
`.191:/work/builds/pblaze3-vector-store-20261201-a1` for image identities and
measurement evidence. The 10 tokens/s target remains open: 19.455 ms/output
must still be removed; four-way issue does not alter matrix DDR bandwidth.

### Four-row matrix retirement and PCIe polling — 2026-12-01

`PreparedProgram::matrix_row_write_plan()` retains E142 destination alignment
and row-write costs during preparation, and concatenation combines those counts.
The diagnostic manifest exposes these separately from vector issue costs. The
optional LunaChip `vector4-row4` profile retires four aligned matrix results per
edge into the existing scratch banks; unaligned destinations remain scalar.
Ordered FP32 accumulation, BF16 rounding and weight layout are unchanged.
All five Qwen positions retain 28 program chunks and five constant payloads byte
for byte. The 496000 rows/output require 124000 writes in the optional profile,
predicting 2.48 ms saved at 150 MHz before prefetch/physical effects. Native phase
passes 5559 tests. The image completed physical and full-model acceptance on
2026-12-02; its measured result is recorded below.

Separately, the accepted four-vector image with a bounded PCIe transport policy
measures 8.636174 tokens/s versus a fresh 8.373065 baseline. Removing redundant
embedding readback and fixed 4 ms poll sleeps cuts host overhead from 4.698807
to 1.059672 ms/output; FPGA time is unchanged at approximately 114.732 ms.
All 24 complete logits arrays are exact, with resident weights and programs.
Active polling uses a CPU thread while a token executes. This software gain
does not establish the performance of the new four-row hardware image.
Evidence is in LunaChip `docs/PBLAZE3_ROW_WRITE4.md` and
`.191:/work/builds/pblaze3-row-write4-20261201-a1`.

The accepted four-row image measures **8.713564 tokens/s**, 114.763598 ms/output
and 17073599.917 FPGA cycles at 150 MHz. All 24 complete logits vectors are
bit-identical, with zero timed weight uploads. Matrix useful weight bandwidth
is 10.857313 GB/s (84.8228% of 12.8 GB/s); whole-output useful bandwidth is
71.0001% of that peak. Against the requested 8.077595 baseline, cumulative
throughput improves 7.8733%; against the optimized-host 8.636174 baseline,
the four-row hardware increment improves 0.8961%.

Actual row writes reconcile exactly with the prepared plan: 496000→124000
cycles/output, saving 2.48 ms. Exposed weight waiting rises 1.571003 ms, so
net FPGA time falls only 0.908348 ms. The preparation diagnostic is therefore
a local write-work estimate, not an end-to-end speedup prediction. Program,
constant and weight bytes remain unchanged. Complete LunaChip regression
passes 1479/1479 after repairing disabled-profile elaboration, and independent
physical reopening confirms setup +0.001 ns / hold +0.017 ns. The current
row4 result is the baseline for the subsequent STORE1 experiment below;
the 10 tokens/s target is not yet met.

### Transactional single-pass STORE preparation — 2026-12-02

`PreparedProgram::store_pass_plan()` retains aligned 64-word burst counts,
fill/replay words and scalar fallback words during preparation; concatenation
combines the counts. The diagnostic manifest exposes these per layer without
rescanning descriptors in timed execution. The plan describes eligible work,
not detected hardware support. All five Qwen positions retain their program
and constant bytes. There are 3270 eligible bursts and 209280 replay words per
output, with no scalar STORE tails in this workload.

LunaChip's optional `vector4-row4-store1` profile observes the initial fill
pass provisionally and publishes argmax only after a successful complete
write response. A failed response, protocol fault or health loss rolls back
the observer; reset clears it. Existing scalar stores retain acknowledged
semantics. BF16 weights, FP32 accumulation order and E142 layout are unchanged.
Removing replay and its priming edge predicts 212550 core cycles (1.417 ms at
150 MHz) per output before DDR arbitration and host variation.

The final b1 image is programmed on `.191` after independent setup +0.010 ns
and hold +0.024 ns qualification. Six resident four-output Qwen3-0.6B trials
improve 8.713564383 to 8.818470132 tokens/s (+1.20394%). FPGA cycles decrease
17073599.917 to 16861087.125; host time falls 114.763598 to 113.398354 ms/output.
All 24 complete 151936-entry FP32 logits match byte-for-byte outside timing;
timed weight uploads are zero. The workload is the same short `Hello` prompt,
150/300/200 MHz and one START/output.

STORE staging halves from 2.7904 to 1.3952 ms, removing exactly the 209280
replay words counted during preparation. Total FPGA time falls 1.416752 ms,
consistent with the additional 3270 removed priming edges. Weight wait remains
32.216599 ms; matrix useful physical weight bandwidth remains 10.857307 GB/s
(84.822712% of MIG peak). Whole-output useful bandwidth rises 71.000074% to
71.854870% because the nonmatrix work is shorter. Those percentages are not
total DDR occupancy. The chip's accompanying exact normalizer repair changes
no accumulation cycle latency or II=2 throughput. Native gates pass 5560
LunaFlux tests and 1482 LunaChip tests, with formal/RTL/vendor and frozen-source
qualification retained. The 10 tokens/s target still requires 13.398354 ms
per output; no weight-microtile speedup is claimed.

See LunaChip `docs/PBLAZE3_STORE_OBSERVER.md`, preparation campaign
`.191:/work/builds/pblaze3-store-observer-20261202-a1`, and the final physical
and measurement campaign `.191:/work/builds/pblaze3-store-observer-20261202-b1`.

### DPF1 adjacent-descriptor prefetch — 2026-12-09

`PreparedProgram::with_descriptor_prefetch()` optionally adds bounded next-matrix
hints after final concatenation/chunking. The diagnostic client's startup flag
is `PBLAZE3_DESCRIPTOR_PREFETCH=1`; it checks hardware capability DPF1 at
`0x801002c8` before executing a hinted plan. The model's weight identity stays
unchanged; program residency identity includes the new tail bytes. See
[PBLAZE3_DESCRIPTOR_PREFETCH.md](PBLAZE3_DESCRIPTOR_PREFETCH.md) for the contract,
actual-model byte comparisons and current qualification state. Default is off.

Full qualification completed 2026-12-10 on `.191`: same-image hints OFF/ON
10.657740→10.825801 tokens/s at 150/300/200 MHz, with all 24+12 complete
151936-entry FP32 logits vectors per mode byte-identical. Weight wait drops
14.925973→13.582269 ms; physical bytes remain 900,198,400/output. Actual timed
programs match the qualified startup plans, and timed weight uploads are zero.

### Contiguous E143 weight stripes — 2026-12-02

LunaFlux's opt-in `contiguous_weights=true` packs each 256-column stripe into
adjacent paired-row 1 KiB slots; LunaChip consumes the same layout with matrix
flag 5 and capability `0x45313433`. The resident identity is
`e14-context16-k256-contiguous/v1`. Both flags and layout must match the board;
legacy E142 weights and operator qualification fixtures cannot be reused under
the new interpretation. The old public defaults remain unchanged.

All 197 complete model matrices independently invert to their original BF16
bytes. Five complete positions retain program/constant bytes except the 890
matrix flags changed 4 to 5; STORE plans remain unchanged. Full native checks
pass 5561 LunaFlux tests and 1483 LunaChip tests. The final physical image
passes setup +0.010 ns / hold +0.031 ns and independent reopening. A new E143
operator fixture preserves every scalar check/output and independently checks
all 65,536 packed matrix coefficients before the real-board full-model run.

Six resident four-output `Hello` trials at unchanged 150/300/200 MHz improve
8.818470132 to **9.149921248 tokens/s (+3.758601%)**. FPGA cycles fall
16,861,087.125 to 16,253,827.083; host time falls 113.398354 to 109.290558 ms.
Weight wait falls 32.216599 to 28.170586 ms and the matrix phase falls
96.061819 to 92.014482 ms. All 24 full 151936-entry FP32 logits vectors match
byte-for-byte outside timing, with zero timed weight uploads and resident
programs. Physical weight traffic remains 1,042,972,672 bytes/output; useful
matrix bandwidth rises 84.822712% to 88.553713%, and whole-output useful
bandwidth rises 71.854870% to 74.555608% of MIG's 12.8 GB/s peak. These are
useful-payload rates, not total DDR occupancy.

At completion of that E143 campaign the board retained its weights/programs;
E144 above now supersedes it. That baseline needed 9.290558 ms/output removed
to reach 10 tokens/s. See LunaChip
`docs/PBLAZE3_CONTIGUOUS_WEIGHTS.md` and
`.191:/work/builds/pblaze3-contiguous-weights-20261202-a1/candidate-run-v2`.
