# PBlaze3 request-local metadata prefetch

2026-12-08. MFP1 capability qualified on the PBlaze3 v20 image.
The adaptive BF16 packing, model identity and resident program format are
unchanged. LunaFlux consumes the device CSR contract; LunaChip imports no
LunaFlux implementation.

Set `PBLAZE3_METADATA_PREFETCH=0` or `1` explicitly to compare serial and
prefetched metadata reads. The client requires capability `0x4d465031` at
`0x801002c0`, writes the idle-only enable at `0x801002c4`, checks readback and
creates `metadata-prefetch.json` before timing. Any other value fails. If unset,
the client does not access these CSRs and remains compatible with older images.
This is an experimental runtime selection, not a new weight format or a reason
to upload already-resident weights again.

The hardware captures the mode per stream and clears it on reset or DDR health
loss. At most three map requests may be outstanding. Payload requests begin
only after all map responses have been validated. No cross-stream metadata
cache is introduced, so host writes cannot leave stale persistent cache entries.

Compare complete logits outside timing, with separate performance reports for
each mode. A separate diagnostic run reads MIG v2's metadata/payload ownership
counters. Extra diagnostic reads must not enter the headline throughput result.
See the [LunaChip design and ABI](../../lunachip/docs/PBLAZE3_METADATA_PREFETCH.md)
for attribution limits and current evidence.

The final native client and both repositories' native phase checks have passed,
as have production-bridge protocol checks and full vendor replay. The first
physical candidate failed setup by 0.128 ns; it has not been programmed. Local
physical repair reuses the routed checkpoint. Candidate v20 has now passed
full setup/hold, reset, DRC and bitstream generation, with 0.000 ns setup and
0.015 ns hold slack. Independent checkpoint reopening also passed complete
timing, reset, CDC and LUT equivalence checks. Physical acceptance was followed
by complete Qwen3-0.6B board validation.
The scheduler, array and MIG clocks remain 150, 300 and 200 MHz.

The runtime OFF/ON comparison measured **10.521969 / 10.657937 tokens/s**,
with 14,097,459.292 / 13,923,268.500 FPGA cycles per output. ON is 1.227%
faster than the historical 10.528702 baseline. Both modes checked 24 full
151,936-entry FP32 logits byte for byte; separate diagnostics checked another
12 per mode. Weights/programs stayed resident, with zero timed weight uploads.
This is the existing Hello/four-output protocol, including first-token prefill.

Request-local map prefetch reduced metadata-associated no-return time from
1.884848 to 0.713965 ms/output; payload-associated gaps grew by 0.010804 ms,
for a net 1.160079 ms reduction. Physical bytes and model/program formats are
unchanged. All classification counts reconcile with legacy MIG counters.
These are AXI ownership labels, not direct DDR bank-cause measurements.
The board is left with prefetch enabled and the same model resident. Explicitly
set `PBLAZE3_METADATA_PREFETCH=1` when selecting this qualified behavior;
the absent-variable path still preserves older-image compatibility.

20 tokens/s has not been reached. Current weight traffic alone requires
70.328 ms at continuous peak MIG bandwidth, so this latency optimization must
be followed by further lossless traffic reduction or greater memory throughput.
