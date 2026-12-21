# DeepSeek 1214 TP2 KV paging

## Contract

The v24 worker implements eight logical sequences on one TP2 pair. Each request retains the input bound of 524,288 positions and an output reservation of up to 16,384. Independent requests do not share state by default. Shared compute time and SSD traffic affect latency. A ninth active request receives 503.

The leader schedules at prompt-chunk and verifier boundaries. A single rank cannot publish or independently activate a prefix. LFV3 checks the width and paging mode on both ranks before the RoCE handshake. Slot identity travels with every verifier and draft operation. Starting a generation, importing its history, sealing, releasing or evicting must complete on both ranks. A broken paired step fails closed. The supervisor must restart the pair together after a fatal transfer error.

## Layout

- Seven compact slots have private storage for 25,088 positions. The scheduler favors them for ordinary requests. The main bank is available for a long request at the same time. A wide lease can use any slot. Private local-attention windows, prediction rings and compressor carry stay on the device.
- A full bank has three half-rate and one full-rate plane for both BF16 compressed values and index keys. A 540,672-position allocation uses 1,320 MiB of values, 330 MiB of keys and 47 MiB of private state per rank. Eight independent full allocations would require 13.26 GiB per rank. The extra compact allocations instead cost about 865 MiB per rank, plus staging, page tags, graphs and host memory.
- The local [LunaCake provider](https://github.com/vectie/lunacake/blob/9f7a52e/internal/nvme/README.md) exports a versioned private ABI. A 64 KiB page holds a whole number of rows. An aligned 512-token boundary falls on a page boundary on all eight planes. Only dirty extents are exported on handoff. Speculative rewinds reload partial pages before any append.
- Prefill restores dense ranges. The next index ranges receive a read-ahead hint before exporting the outgoing dirty pages. During decode with missing value pages, the engine splits the original AOT graph after each of the eight index selections. It reads the real shortlist, deduplicates page ids across verification rows and issues read-ahead hints before loading missing pages into their original offsets. A resident step keeps the single graph. Page fills block the consuming attention stage. No key quantization, top-k change or change to the MTP acceptance policy is involved.

## Private reuse

Set `cache_prompt: true` on a trusted direct runtime request to retain its completed aligned prompt prefix. The server returns an opaque `usage.prompt_cache_key` with the final usage. Treat this capability as private. On the next request, pass it as `prompt_cache_key` alongside the complete input. Invalid, mismatched or expired references recompute. The token ids and all image embeddings crossing the saved prefix must match. The last chunk is always evaluated to generate logits. Check `usage.prompt_tokens_details.cached_tokens` for the reused count. No prompt or handle is emitted to the service log.

The directory retains at most one checkpoint per configured slot in total. Entries expire after one hour, with a sweep every thirty seconds. Active readers keep their own references. Volumes are encrypted anonymous files with in-memory seals and keys. Restart discards them. This interface is an extension of the worker endpoint. A front end that whitelists OpenAI fields must explicitly support and protect the handle before offering reuse. Ordinary clients need no extension to use the larger capacity.

## Activation and rollback

Set `LUNAFLUX_PARALLEL=8`, `LUNAFLUX_NVME=1`, `LUNACAKE_KV_PROVIDER` (absolute path to the verified shared object) and `LUNACAKE_KV_DIRECTORY` (worker-owned local directory, mode 0700) on both TP ranks. Keep the v21 cubin. Allow capacity for eight active volumes, eight retained snapshots and borrowed generations that await release. Do not use a public or shared directory.

Verify `nvme_paging`, `shared_sequence_tokens` and `max_concurrent_requests` at the private model endpoint. Track both machines' available memory and process swap separately. Drain the leader before replacing the two user service drop-ins together. Disable paging on both ranks to restore the compact layout and exclusive long mode. To roll the binary back, restore the saved v23 drop-ins on both machines, reload user systemd, restart the peer first and verify an actual completion on the leader.
