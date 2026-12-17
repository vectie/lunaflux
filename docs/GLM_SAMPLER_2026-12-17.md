# Full-vocabulary sampling on two GB10s

The serving GLM 5.3 Flash plan uses 154,880 logits padded to 262,144,
a four-row sampling envelope, and a 256-thread block. Its output owner
is rank 1. Both ranks load their own AOT module. Measurements below use
the production BatchedDeviceSampler, including parameter upload, all 171
compare/exchange descriptors, weights and finish, and result retirement.
They exclude the decoder and HTTP. No request-path compilation was added.

## Hypothesis and change

Replaying the full logical network through global memory for XOR distances
below 32 wastes bandwidth. For a power-of-two extent of at least 32, a
distance below 32 cannot cross a warp. The first local matching of each
merge now performs all its descending local matchings in registers with
shuffle XOR. Later local descriptors return early to preserve compatibility
with the existing executor. Wider matchings and sub-warp arrays follow the
original path. The F64 prefix scan already holds exactly the retained mass.
Use that result (or the total without nucleus filtering) in the draw.
Do not use a tree reduction that changes the selected probability boundary.

## Paired measurements

[Five raw pairs per shape](GLM_SAMPLER_2026-12-17.json), alternating order,
48 repetitions per side after warmup. The host monotonic clock is in ms.
Per-pass resolution is about 21 microseconds. The workload uses a fixed
F32 vector with repeated values, temperature 1, top_p 0.95 and one seed
per row. Every timed token must match an independent CPU sampler. The
bitwise and maxabs fields refer to the returned token IDs only. They make
no assertion about unobserved scratch bytes or other workloads.

| GB10 | Live rows | Old median | New median | Median paired reduction |
| --- | ---: | ---: | ---: | ---: |
| .178 | 1 | 9.729 ms | 9.000 ms | 7.49% |
| .178 | 4 | 11.500 ms | 10.500 ms | 8.70% |
| .179 | 1 | 9.896 ms | 9.167 ms | 7.37% |
| .179 | 4 | 11.708 ms | 10.604 ms | 9.43% |

Every pair improved by at least 7.28%. Both ranks passed the 24-case
twice-repeated oracle including equal logits, nonfinite inputs, tails,
partial rows, greedy, sampling and EOS-independent empty work. A 13-value
run exercises the sub-warp path. Full-vocabulary and 513-value memcheck
reported zero errors and zero leaked bytes. The 513-value synccheck passed.
The first unfiltered racecheck ran out of its 6 GiB cap on both machines.
The repeat followed the repository racecheck scope for the shared-memory
init kernel, with two workers and a 12 GiB limit. It reported no hazards.
This does not establish a whole-network racecheck pass.

Nsight Systems node traces of the **mixed** fixture attributed 92.8% of
old sampler kernel time on .179 and 91.4% of new sampler kernel time on
.178 to luna_full_sampling_finish. Different machines and instrumentation
preclude a latency comparison from these traces. cuobjdump on .179 shows
two SHFL instructions in the new module and none in the old module.
Administrative performance counters are restricted. The bandwidth
explanation remains a hypothesis. The remaining ordered F64 scan merits
a separate experiment. These traces say nothing about the percentage of
end-to-end time spent in the sampler or TensorFold's hardware utilization.

## Reproduction

Use an idle device with the 32 GiB MemAvailable floor and externally
bounded memory, swap and runtime. Build cmd/full_sampling_probe native
release. Export with `export FILE.cu 154880 4`, then use nvcc -O3 -lineinfo
-std=c++17 --fmad=false --cubin -arch=sm_121. Retain the previous module.
Use benchmarks/gpu_pipeline/ako_trial.mbtx with strict bitwise checking,
a minimum gain of 0.01, and these two argument lists for the probe.

```text
pair OLD.cubin 154880 4 NEW.cubin 1
pair OLD.cubin 154880 4 NEW.cubin 4
```

With the installed Moon toolchain the AKO script's import block required
frontmatter delimiters in its staging copy. The trial logic was unchanged.
The timed probe SHA-256 was
`9e784d8c1947f8b8d1a87e0e574718b849aa37c097d6c9f84c99cccc7a3cbc07`.
An argument count check was added after timing. The serving executable
remains `22012d7a8eb6a57984c95f2c12a9d47dc629f3fb803837881cc133e3ca64d441`.

| Rank | Original sampling module SHA-256 | Candidate SHA-256 |
| --- | --- | --- |
| 0 | 8224cf5889905d4c52ec1690c7d7f39e6b469a0f0045391d5af9e37c0e2c3afe | 67cba8a605245abbf2828ef3842f7ddd81160e4087a55ee6bf8dc0b65085b12e |
| 1 | fd1be5a37ec978413f56d0a01988e256037ccffb483a2d8d271c1eb7cea81505 | 79cec3560accf115d0af265c4d3ee6f099b60396ad30e7cbce43ca482937187d |

## Serving check

On the two-node GLM service, one matched seed-17 streaming replay of
MoonTown's four spark-pilot tasks took 64.893 s before replacement and
64.942 s after (+0.08%). All four response bodies matched, with 771
generated tokens in each replay. This is no measurable end-to-end win.
The on-disk change selects only the new sampling_module in resident.json
on each rank. Roll back as a stopped pair using the corresponding original
module above, then check both ranks and an authenticated inference again.
