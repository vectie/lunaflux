# DeepSeek 1214 on two Sparks · December 22, 2026

## Findings

A 74,869-token request previously took 275.105 s from admission after
tokenization to the first model token. Two replays on the old engine
averaged 275.416 s. The new engine took 249.373 s cold and 0.871 s after
restarting both workers with the prefix saved. Cold prefill work moved
from 271.85 to 300.24 tokens/s. For the eight shorter requests the mean
cold first-token time only moved from 15.038 to 14.890 s.

With automatic prefix matching, the first request after each restart
still sent the complete input. Each run reused 115,200 of 116,807 tokens
(98.62%) across nine requests. A reused 74,752 tokens, leaving 117 to
compute. The two worker restarts restored 9 of 9 checkpoints per rank.
Rank 0 measured 1,030 ms and 857 ms for checkpoint verification and
agreement. Rank 1 measured 1,029 ms and 856 ms. Each rank retained about
775 MiB of encrypted extents and 5.7 MiB of grants.

Loading the model still took about three minutes. The new processes were
ready for traffic about 185 s and 182 s after the leader started, including
recovery. All requests below start **after** readiness. On the second
restart the client measured **8.449 s** to the first nonempty text delta
for A through MoonGate. Input preparation alone took 7.149 s. Heartbeats
and empty stream headers are excluded. No equivalent client first-delta
timer was used in the baseline.

## Controlled replay

The resident launcher stopped issuing new work while outstanding work
drained. We replayed one private MoonClaw packet per resident, with its
actual history, tools and evidence declarations. A used wake 286, B–I
used 404, 349, 349, 396, 328, 284, 338 and 308 respectively. E used a
short opening task from its history, not the concurrent 182,364-token
production request. Requests were serial A through I to isolate computation
from queueing. This does not measure nine-way simultaneous throughput.
No tool execution, research-state update or external notification occurred
as a result of replay.

- Hardware was the same TP2 RoCE pair on .178 and .179 with eight serving
  lanes, the same DeepSeek-V4.1-Flash-1214 weights, speculative policy and
  streaming endpoint via MoonGate. Output cap was 512. No output hit it.
- Old was LunaFlux `f0da6331e`, image `3b12e6029035`, LunaCake `9f7a52e`.
  New used service binary `909e2595d4a6`, image `5682b3dd6793` and
  [LunaCake 37135fb](https://github.com/vectie/lunacake/commit/37135fb)
  provider `22e297f70a69`. Artifact IDs are SHA-256 prefixes.
- Old 1–2 and New 1–2 disabled reads and writes with `cache_prompt=false`.
  Fill enabled server matching on empty storage. R1 and R2 repeated the
  identical Fill packets after separate service restarts. Old volumes
  were anonymous. Cold timings isolate the kernel change, while R1 and
  R2 also include the benefit of reusing previous work.

All first-token times below are the server's `first_ms` in **milliseconds**.
They exclude request receipt and tokenization. Reuse is per restart.

| Agent | Input | Reused | Old 1 | Old 2 | New 1 | New 2 | Fill | R1 | R2 | Output |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 74869 | 74752 | 276206 | 274626 | 249859 | 248886 | 249654 | 871 | 870 | 297 |
| B | 5851 | 5632 | 16886 | 16871 | 16750 | 16688 | 16718 | 814 | 813 | 59 |
| C | 5531 | 5120 | 15765 | 15747 | 15637 | 15572 | 15663 | 1237 | 1257 | 64 |
| D | 5195 | 5120 | 15014 | 14962 | 14857 | 14794 | 14899 | 456 | 452 | 51 |
| E | 2893 | 2560 | 8252 | 8226 | 8197 | 8152 | 8449 | 1109 | 1125 | 13 |
| F | 5793 | 5632 | 16669 | 16671 | 16582 | 16487 | 16651 | 662 | 660 | 64 |
| G | 5381 | 5120 | 15408 | 15397 | 15270 | 15217 | 15369 | 889 | 894 | 68 |
| H | 5646 | 5632 | 16220 | 16141 | 15999 | 15945 | 16058 | 188 | 185 | 64 |
| I | 5648 | 5632 | 16210 | 16175 | 16070 | 16018 | 16101 | 193 | 196 | 61 |

The sum of client completion times for all nine requests was 424.481 s
and 421.983 s on old, 396.886 s and 394.411 s on new cold, 396.067 s
for Fill, and 33.645 s and 32.840 s on R1 and R2. Cold throughput over
the whole sample was 295.19 → 317.01 input tokens per second of prefill
work. Only cold requests are used for this throughput metric.

Each round returned two full answers and seven tool calls. All 45 new
responses matched the original nine answers by byte comparison of
concatenated text, ordered function names and arguments, termination reason,
prompt and generated token counts. Request IDs and per-call IDs were
excluded. This is a regression check on the frozen sample. It does not
measure the truth of research claims, returns or general model accuracy.

## Implementation and checks

Four adjacent sparse candidates share a warp's query loads, including
shortlisted blocks beyond 16,384 keys. The score index stays compact even
when the key gather is indirect. A warp scans radix counts and packs
greater and tied candidates together. Stable tie order, top-k, FP32
per-head reduction order, attention and MTP acceptance are unchanged.

Use `deepseek_prefill_pair OLD.cubin NEW.cubin 5 sparse` with the CUDA
driver harness under `benchmarks/gpu_pipeline`. The x86 validation host
compared the extracted sparse symbols on its RTX 2080, across the
shortlist threshold, partial blocks, tied and distinct data. All 26
comparisons matched byte for byte. Compute Sanitizer memcheck found zero
errors. Those timings are not Spark throughput.

LunaCake passed 173 module tests. Both the provider and binding probes
passed ASan/UBSan with leak detection. The standalone restart probe
also passed in isolated directories on both Sparks. LunaFlux passed
48 targeted tests. The full suite passed 5,724 of 5,734 compared to
5,722 of 5,732 previously. The same ten GLM packed-expert tests failed
in both logs. See [paging](DEEPSEEK_1214_PAGING.md) for restart boundaries
and rollback.

## Live traffic after resuming the resident launcher

From 20:31:30 through 20:39:40 CST on the leader, nine residents were
running their own sessions with up to eight requests admitted together.
Of 18 prefix decisions, 14 reused a nonzero prefix. The service reused
162,304 of 617,175 input tokens (26.30%). Thirteen responses completed
within the window. The counts cover admissions, including work that was
still running, and are not a matched latency experiment. There were no
logged checkpoint publication or peer transaction failures in this window.

The restarted service still had to fill cold histories, including 83,078
and 188,504 tokens. A request with 26,633 tokens restored 5,632 and spent
67.289 s in prefill work plus 404.048 s waiting, for 471.337 s to the first
model token. Its 30,447-token continuation restored 26,624 tokens. Queueing
remains a separate bottleneck. The controlled 98.62% reuse ratio should
not be used to predict a changing resident workload.
