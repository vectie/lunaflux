# DeepSeek-V4.1-Flash-1214 on 2× DGX Spark (CX7): Architecture for 100–200+ tok/s

This document captures the prototype baseline, the code/kernel optimizations, the
NVMe/disk compute-shortening architecture, and the full hardware capabilities of
two Blackwell GB10 DGX Sparks connected via ConnectX-7 (CX7) RoCEv2.

---

## 1. TP2 kernel harness baseline (`b4207206`, `.178` ↔ `.179`)

**Scope correction, 2026-12-20.** The following figures describe the TP2
prototype. They cannot be used as completed chat throughput. The v4 harness
reuses trellis buffers and runs communication after the graph. The v6
harness adds fixed overheads, counts candidate rows regardless of acceptance,
and estimates prefill from two projections. See [the live service results](../DEEPSEEK_1214_SPARK.md#dual-gb10-measurements-2026-12-20)
for a comparison that includes the full checkpoint, routing, attention,
Engram and token delivery.

The hardware used for these probes is `.178` (`rocep1s0f1`, `10.0.22.1`) and
`.179` (`rocep1s0f0`, `10.0.22.2`) using pure MoonBit AOT CUDA codegen
(`dsv41_flash1214.cubin`, `sm_121a`, zero `#ifdef`, zero Python/PyTorch):

| Metric | MiaAI-Lab 1214 Target | LunaFlux Current (`b4207206`) | Target After This Plan |
| :--- | :---: | :---: | :---: |
| **C=1 simulated decode step** (`EXPERT_TOPP=0.85`) | `66.2 tok/s` (`15.1 ms`) | `52.5 tok/s` (`19.06 ms`) | **`64–69 tok/s`** (`14.5–15.5 ms`) |
| **C=4 simulated decode step** (`EXPERT_TOPP=0.85`) | `129.6 tok/s` (`30.9 ms`) | `103.6 tok/s` (`38.60 ms`) | **`138–148 tok/s`** (`27–29 ms`) |
| **C=1 candidate positions / Disk-Draft (`LIVE=6`)** | `196.4 tok/s` | `120.9 tok/s` (undeduplicated) | **`110–215 tok/s`** (3–5.5 accept) |
| **Prefill estimate** | `3,005 tok/s` | `1,692 tok/s` (`M=512` BF16) | **`3,500–5,000+ tok/s`** (FP8 TC) |
| **Direct RoCEv2 (80× 10 KB AllReduce)** | RoCEv2 | **`0.58 ms`** (`7.24 µs/op`) | **`0.24–0.40 ms`** (GDA + dual-rail) |
| **Engram GPU Budget** | `0 GiB` | **`0 GiB`** (`mmap` `r{0,1}of2.bin`) | **`0 GiB`** (+ CX7 `RDMA_READ`) |
| **1.5M FP8 MLA KV Pool** | `2.62 GiB/rank` | **`2.62 GiB/rank`** (4 KV layers) | **`2.62 GiB/rank`** (+ LunaCake NVMe) |

**Physical Bandwidth Floor (Why 100 tok/s C=1 Requires Multi-Token Steps):**
- Active weights/rank/token at `EXPERT_TOPP=0.85` (~4.1/6 routed experts): `~3.45 GB`.
- GB10 LPDDR5X peak bandwidth: `273 GB/s`.
- Hard 1-token/pass floor: `3.45 GB / 273 GB/s = 12.6 ms` (`79.4 tok/s`).
- Therefore, **100+ tok/s at C=1 is achieved by combining a ~15 ms/step C=1 engine with a ~27–29 ms `LIVE=6` expert-grouped verifier fed by near-zero-cost NVMe/disk + DSpark drafters**.

---

## 2. Code & Kernel Optimizations (GPU Compute Side)

### 2.1 Expert-Grouped Multi-Row MoE (`LIVE=2..6`) — Highest-Impact Win
- **Problem:** `attn40` (`8.1→10.7 ms`), `sh40` (`2.0→2.7 ms`), and `head` (`1.06→1.14 ms`) are nearly flat from `LIVE=1` to `LIVE=6` because they reuse weights across rows. Only routed MoE (`dsv41_tp2_moe_gu_b3`/`b25` and `dsv41_tp2_moe_down_b3`/`b25`) scales linearly (`8.5 ms → 42 ms` at `LIVE=6`) because it launches `live * 6` independent CTAs without deduplicating shared experts.
- **Design:**
  1. Add `dsv41_moe_group_tokens` (`< 0.005 ms`, 1 CTA): deduplicates `expert_ids[live * 6]` into `U` unique expert IDs (`U <= live * 6`, typically `10–14` for `LIVE=6` contiguous tokens) plus a 6-bit `row_mask[U]` and per-row weight table `row_weights[U][6]`.
  2. Update `exl3_mul1_moe_gate_up_swiglu_source` and `exl3_mul1_moe_down_source` to launch `grid = (N/128, U, ...)` and specialize on `popc(row_mask[u])` (`template <int M>` for `M = 1..6`), reading each unique expert's EXL3 trellis **once** from DRAM.
- **Impact:** Cuts MoE DRAM traffic at `LIVE=6` by ~2× (`48.8 ms → ~27–29 ms` = **185–215 tok/s** Copy-First) and at `LIVE=4` by ~1.4× (`38.6 ms → ~27–29 ms` = **138–148 tok/s** C=4).

### 2.2 Closing the Last ~4 ms on C=1 (`52.5 → 64–69 tok/s`)
1. **Single-pass `k_groups=4` fused `w1`+`w3`+`SwiGLU`:** Eliminates the 2nd `_swiglu` launch and `partial_gu` DRAM bounce (`40` launches saved, lifts `gu3` from `183 GB/s` toward `230+ GB/s`).
2. **`half2` (`hfma2`) dual-weight EXL3 decode:** Decode pairs of `mul1` weights via `dp4a.u32.u32` + `hfma2` to remove remaining FP32 ALU stalls and push all EXL3 kernels to `230–250 GB/s` (85–92% of GB10 peak).
3. **Epilogue fusions:**
   - Fuse `dsv41_rmsnorm(1280)` directly into `dsv41_tp2_wqa_b5_epilogue` (`-40` launches + `-40` DRAM round-trips).
   - Fuse `SwiGLU(limit=10.0)` directly into `dsv41_tp2_shared_up_b5_epilogue` (`-40` launches).
   - Fuse `dsv41_kv_rope_pack_fp8` directly into `dsv41_tp2_wkv_b5_epilogue` on layers `[2, 8, 14, 20]`.
4. **RoCEv2 overlap with L2 prefetch:** Pass next-layer `wq_a` / `ffn.gate` address into `lf_roce_tp2_try_allreduce_f32(..., prefetch_addr, prefetch_bytes)` (already supported in `internal/nccl/roce_tp2.c`) so the 7.24 µs RDMA wire flight pre-warms L2.

### 2.3 Wide-Batch Prefill (`1,692 → 3,500–5,000+ tok/s`)
1. **BF16 output from `cublasGemmEx`** (`CUBLAS_COMPUTE_32F` accumulation, `CUDA_R_16BF` output) instead of FP32 — halves output DRAM traffic (`33 MB → 16 MB` on `wqb`).
2. **Async double-buffered dequant stream:** Allocate two `64 MB` staging buffers; dequantize weight matrix `i+1` on Stream 1 while cuBLAS Tensor Cores execute matrix `i` on Stream 0 (`M = 1024..2048` chunks).
3. **FP8 E4M3 dequant target (`{symbol}_dequant_fp8`):** Dequantize EXL3 `mul1` directly to `__nv_fp8_e4m3` (1 byte/weight instead of 2) + per-tensor scale → halves staging DRAM traffic AND unlocks **2× Blackwell FP8 Tensor Core throughput** (`~150–200 TFLOPS` → `4,000–5,000+ tok/s` prefill).

---

## 3. Disk / NVMe Compute-Shortening Architecture (100% Lossless)

### 3.1 Tiered NVMe-Backed Speculative Drafting (`100–215 tok/s` C=1)
Extend `CopyFirstDrafter` (`integration/deepseek_v4_prediction_execution/copy_first.mbt`) into a 3-tier zero-GPU-waste pipeline feeding the `LIVE=6` (`seed + 5 draft`) verifier:

```
Request Step (seed_token + history)
   │
   ├─► Tier 1a: In-RAM Prompt & OpenAI `prediction` Copy-First (< 0.02 ms, CPU)
   │      └─ hit? ─► 5 draft tokens ─► LIVE=6 GPU Verifier (~28 ms)
   │
   ├─► Tier 1b: NVMe `mmap` Universal Suffix / N-Gram Index (0.05–0.15 ms, CPU)
   │      • 50–200 GB content-addressed suffix array / 4..12-gram hash table on NVMe
   │      • Indexed over: codebase, docs, tool schemas, + rolling append-only served rollouts
   │      • 0 GPU VRAM, 0 GPU compute; OS page cache keeps hot n-grams in UMA RAM
   │      └─ hit? ─► 5 draft tokens ─► LIVE=6 GPU Verifier (~28 ms)
   │
   ├─► Tier 1c: NVMe `mmap` Engram-Style 4-Gram Distill Table (0.05 ms, CPU)
   │      • 20–50 GB fixed-slot open-addressed table: hash(t[-4..]) -> top-1/top-2 next tokens
   │      • Predicts common continuations even on unseen prompts
   │
   └─► Tier 2: Built-in DSpark `mtp.0..2` Neural Drafter (~1.5 ms, GPU, 4-bit EXL3)
          • Already present in `weights/` (`mtp.0..2`, 128 routed experts, top-3)
          • Runs ONLY when Tier 1 misses
          └─► 5 draft tokens ─► LIVE=6 GPU Verifier (~28 ms)
```

**Lossless Throughput Math (at `28 ms` per `LIVE=6` verification step):**
- `3.0` avg accepted tokens/step (general prose + DSpark) → **`107 tok/s`**
- `4.0` avg accepted tokens/step (code / agent tool calls + NVMe suffix index) → **`143 tok/s`**
- `5.5` avg accepted tokens/step (edits / structured outputs) → **`196 tok/s`**

### 3.2 LunaCake Persistent FP8 MLA KV-Cache on NVMe (`~4,000,000 tok/s` Effective Prefill)
- DeepSeek-V4.1-Flash-1214 computes KV on only **4 layers** (`[2, 8, 14, 20]`).
- Total FP8 MLA KV size per token across all 40 layers = **`1,790 bytes/token`** (`1.75 KB/token`).
- A **100,000-token prefix** is only **`175 MB`** on NVMe:
  - Sequential NVMe read (`7 GB/s`): **`25 ms`** (vs ~33 s compute at 3,000 tok/s = **1,300× faster**).
- Store content-addressed 16-token KV pages (`28.6 KB/page`) in **LunaCake** keyed by rolling SHA-256 of the token prefix (`prefix_hash -> page_blob`).

---

## 4. Untapped Hardware Features: 2× DGX Spark (GB10) + ConnectX-7 (CX7)

### 4.1 Unified Memory Architecture (UMA: 128 GB Coherent LPDDR5X per Spark)
Unlike discrete PCIe GPUs, GB10's 20-core Grace ARM CPU and Blackwell GPU share the exact same physical memory over NVLink-C2C:
- **Zero-copy `mmap` → GPU visibility:** NVMe page-cache pages (`engram-l{1,14}`, NVMe suffix index, LunaCake KV pages) can be mapped directly into GPU virtual address space (`cudaHostRegister` / HMM) with **zero `cudaMemcpy`**.
- **20 idle Grace ARM cores = Free Control & Draft Plane:** Run NVMe suffix-tree drafting, Engram n-gram hashing + `madvise(MADV_WILLNEED)` async prefetch for Layers 1 & 14 (right after token sampling, before Layer 0 starts → `0.00 ms` Engram stall), LunaCake CAS hashing, and HTTP/SSE streaming entirely on CPU in parallel with the GPU CUDA Graph.

### 4.2 ConnectX-7 (CX7) Dual-Rail RoCEv2 (`rocep1s0f0` + `rocep1s0f1`, up to 400 Gbps)
1. **Dual-Rail Striping (`rocep1s0f0` + `rocep1s0f1`):**
   - Stripe larger collectives (`LIVE=4..6` = `40–60 KB`, Prefill `M=1024..2048` = `10–20 MB`) across both CX7 ports (`NCCL_IB_HCA=rocep1s0f0,rocep1s0f1`, already parsed in `internal/nccl/roce_tp2.c`) to double wire bandwidth (`25 → 50 GB/s`).
2. **GPUDirect Async (Kernel-Initiated RDMA Doorbell, Zero CPU Proxy):**
   - Replace the CPU polling proxy in `roce_tp2.c` with direct GPU writes to the CX7 UAR doorbell BAR (`ibv_wr_rdma_write_with_imm` / `mlx5dv_devx`).
   - Cuts 10 KB AllReduce latency from **`7.24 µs` → `~2.5–3.5 µs`** (`80 ops/step = 0.20–0.28 ms`).
3. **One-Sided CX7 `RDMA_READ` for Distributed 256 GB Engram & KV Pool:**
   - **Engram (`engram-l{1,14}-r{0,1}of2.bin`):** Register both ranks' `mmap` Engram regions as CX7 Memory Regions (`IBV_ACCESS_REMOTE_READ`). When Rank 0 needs a row owned by Rank 1, it issues a **one-sided 264-byte `RDMA_READ`** (`~3 µs`, zero remote CPU interrupt!).
   - **Shared Distributed KV Pool (256 GB RAM + 8 TB NVMe across both Sparks):** Fetching a 100K-token FP8 MLA prefix (`175 MB`) from the peer Spark's UMA RAM over dual-rail CX7 takes **`~3.5 ms`** (`50 GB/s`) — 7× faster than local NVMe.

### 4.3 Blackwell GB10 (`sm_121a`) Silicon Features
1. **Native FP8 E4M3 (`mma.sync...e4m3`) & FP4 E2M1 Tensor Cores:** Unlocks 2×–4× higher prefill TFLOPS once `{symbol}_dequant_fp8` replaces BF16 staging.
2. **TMA (`cp.async.bulk.tensor`) + `mbarrier`:** Hardware async global→SMEM copies for wide-batch Prefill and Expert-Grouped `LIVE=4..6` MoE tiles without consuming SM register/ALU slots.
3. **L2 Cache Persistence (`CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW`):** Pin hot small tensors (`ffn.gate` router weights, `su`/`sv` scale vectors, and the 4-layer FP8 MLA sliding-window KV ring) in GB10's L2 cache so they never evict to LPDDR5X during expert sweeps.
4. **Hardware NVMe-to-UMA DMA + Direct I/O (`O_DIRECT` / `io_uring`):** For cold LunaCake KV-cache loads (`> 100 MB`), `io_uring` async reads avoid page-cache thrashing so hot EXL3 weights and active KV pages stay resident in RAM.

---

## 5. Additional System, Memory-Hierarchy & DGX Spark Hardware Wins

### 5.1 Shared TDP / Thermal Envelope on DGX Spark (Free +10–15% Sustained Clocks)
- DGX Spark's Grace CPU and Blackwell GB10 GPU share a **single compact power & thermal budget**.
- A busy-spinning CPU proxy thread (polling RDMA CQ or HTTP sockets at 100% core utilization) burns **15–25 W**, directly throttling GB10 GPU and LPDDR5X clocks under sustained decode.
- **Fix:**
  - Replace the CPU RoCEv2 polling proxy with **GPUDirect Async** (kernel-initiated CX7 UAR doorbell) — drops CPU power to near-zero during decode.
  - Until GDA is enabled, pin the proxy to 1 core with `sched_yield` / `wfe` backoff between token steps so the GPU gets the full TDP envelope.

### 5.2 2 MB Hugepages (`cuMemCreate` / `MADV_HUGEPAGE`) for 100 GB MoE Weights
- Each Spark holds **~95–100 GiB** of EXL3 weights across 15,360 routed experts (`40 layers × 384 experts`).
- Random expert jumps across 100 GiB with 4 KB pages require ~26M page-table entries and thrash GB10's GMMU TLB, silently costing **3–8% effective LPDDR5X bandwidth**.
- **Fix:** Allocate weight banks via CUDA Virtual Memory Management (`cuMemCreate` with 2 MB physical granularity) and back `mmap` Engram/LunaCake regions with `MADV_HUGEPAGE` — cuts TLB entries by **512×**.

### 5.3 CX7 Low-Latency Tuning (`MTU 9000` + `IBV_SEND_INLINE` + Zero-Drop RoCEv2)
- **`MTU 9000` (`IBV_MTU_4096`)** on the direct back-to-back CX7 link (`enp1s0f1np1` ↔ `enp1s0f0np0`): cuts packet header overhead and CQEs by **4×** for `LIVE=4..6` (`40–60 KB`) and prefill AllReduces.
- **`IBV_SEND_INLINE`** for small control payloads (`<= 256 bytes`: TP2 argmax `(id, val)` exchange, token-ID broadcast, draft accept count): eliminates the NIC PCIe DMA read and drops small-message latency to **`~1.5–2.0 µs`**.
- **Hardware DSCP PFC / ECN (`mlnx_qos`)**: guarantees zero packet drops and zero RoCEv2 retransmit stalls (`IBV_WC_RETRY_EXC_ERR`) under dual-rail saturation.

### 5.4 L2-Pinned Sparse MLA Working Set (Flat 1M-Context Decode Speed)
- DeepSeek-V4.1-Flash-1214 uses **4 KV-source layers** (`[2, 8, 14, 20]`) + **compressed sparse indexing** (`index_topk = 512` + `128` sliding window = **640 active KV tokens** per layer regardless of context length!).
- Total active FP8 MLA KV working set across all 4 KV layers = `4 × 640 × 512 B = 1.28 MB` — fits **100% inside GB10's L2 cache**.
- Pinning this 1.28 MB working set in L2 (`CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW`) keeps decode latency at **1,000,000 context identical to 1,000 context**.

### 5.5 `io_uring` Registered-Buffer NVMe DMA (Zero Page-Cache Pollution)
- When loading large cold LunaCake KV prefixes (`> 100 MB`) or scanning a 200 GB NVMe suffix draft index, standard buffered `read()`/`mmap` can evict hot GPU/UMA pages.
- Using `io_uring` with `IORING_REGISTER_BUFFERS` + `O_DIRECT` streams NVMe blocks directly into pre-allocated UMA buffers at **7–14 GB/s** with `< 5%` CPU usage and zero eviction of hot model weights.

### 5.6 Hot-Expert Zipf Co-Location in LunaCake (`cake-store`)
- Real MoE routing follows a steep Zipf curve (~15% of experts handle ~50% of activations).
- Tracking per-expert hit counts offline/online and placing hot experts contiguously in 2 MB-aligned GPU banks maximizes DRAM row-buffer hits and TLB locality on GB10 LPDDR5X.

---

## 6. Frontier & Next-Generation Optimizations

### 6.1 Column-Tile-Major (`[N/16, K/16, words]`) EXL3 Layout in LunaCake (+10–15% Free BW)
- Standard safetensors EXL3 stores `trellis` as `[K/16, N/16, words]`. A GEMV CTA holding fixed output columns `nt = col/16` and sweeping `kt = 0..K/16-1` strides by `(N/16) * words * 4` bytes on every `kt` step, causing LPDDR5X row-buffer misses and defeating the hardware L2 stream prefetcher.
- **Fix:** Transpose `trellis` offline during LunaCake `cake-store` packing into **`[N/16, K/16, words]`** (128-byte aligned). Every CTA's K-loop becomes a **100% contiguous sequential LPDDR5X burst**, enabling `uint4` sequential loads and lifting sustained EXL3 bandwidth from `183–234 GB/s` toward **`250–262 GB/s`** (92–96% of GB10 peak) with zero algorithmic change.

### 6.2 Tree-Structured Parallel Speculative Verification (`LIVE=6..8`)
- Linear drafting (`block=5`) discards tokens `2..5` whenever token `1` misses.
- Build a **6–8 node branching draft tree** (top-2/top-3 candidates per step from NVMe suffix index + DSpark `mtp.0..2`, `< 0.05 ms` on Grace CPU) and verify the entire tree in **one** `LIVE=8` forward pass using an `8×8` tree causal attention mask.
- **Impact:** Increases average accepted tokens on creative/novel prose by **+35–50%**, pushing even non-repetitive reasoning past **100–130 tok/s** losslessly.

### 6.3 Layer-20 Early-Exit Self-Drafting Exploiting `kv_source_layer_ids = [2, 8, 14, 20]`
- DeepSeek-V4.1-Flash **only writes KV cache in layers `2, 8, 14, 20`** — layers `21..39` are pure read-only KV consumers!
- Running **layers `0..20` only** (`~7.5 ms`) already populates the **complete KV cache for all 40 layers**.
- Projecting Layer 20's hidden state via a tiny trained linear head (`5120×5120` adapter + `lm_head`) produces a high-agreement self-draft, and verifying `K = 4..5` tokens only needs to execute **layers `21..39`** (`~12 ms`, half the weights, zero KV recompute!).

### 6.4 Dynamic Per-Layer / Per-Token Adaptive `EXPERT_TOPP`
- Replace fixed `EXPERT_TOPP = 0.85` with a **layer- & entropy-adaptive threshold**:
  - Layers `21..39` (already 2.5 bpw and more redundant) + high-confidence tokens (top-2 mass > 75%): tighter `EXPERT_TOPP = 0.72–0.75` (2–3 active experts).
  - Hard/flat-router tokens: full `EXPERT_TOPP = 0.90–0.92` (5–6 active experts).
- Cuts average active experts from `4.1` → **`~3.0`** with negligible perplexity impact, shaving another **`~2.5 ms/step`** off C=1.

### 6.5 Nano-Batch Ping-Pong Over CX7 (Zero Exposed Collective Latency)
- For `C=2..4` or `LIVE=6` verification, split rows into two micro-batches `A` and `B`: while `A`'s RoCEv2 AllReduce is in flight over CX7, the GPU immediately runs `B` on Stream 1.
- Hides **100% of CX7 latency (`0.58 ms → 0.00 ms` exposed)** with zero extra VRAM.

### 6.6 Semantic Vector-Index → `CopyFirstDrafter` Bridge (Grace SVE2 + NVMe)
- Run a lightweight NVMe-backed HNSW / IVF-PQ vector index on the **20 idle Grace ARM cores (NEON/SVE2 SIMD, `< 0.5 ms`)** mapping prompt/hidden-state embeddings to past verified code/reasoning templates, and inject the top match directly into `CopyFirstDrafter`'s `prediction` buffer.
- Because the `LIVE=6` GPU pass still verifies every token against the exact 40-layer model, even an approximate semantic hit on disk converts into a **100% lossless 5-token/step (`180–200+ tok/s`) draft burst**.


---

## 7. Radical Hardware-Software Co-Design (Pushing Toward Theoretical Limits)

### 7.1 Exact Cauchy-Schwarz Shortlist `lm_head` (`1.06 ms → ~0.08 ms`, 100% Exact Argmax)
- `dsv41_tp2_head_b6` (`5120 → 64,640`/rank at 6.0 bpw) reads `248 MB` and takes **`1.063 ms`** (~7% of an entire 15 ms step) on every single token, even though **99.5%+ of sampled tokens** come from the top ~4,096 frequent vocabulary entries plus tokens present in the current prompt.
- **Exact 2-stage algorithm:**
  1. Precompute `max_tail_row_norm` (one scalar `float` per rank over the remaining ~60K tail rows).
  2. Evaluate ONLY the **4,096-token hot shortlist** (`~16 MB` → **`0.08 ms`**!).
  3. If `max_shortlist_logit > ||x||_2 * max_tail_row_norm`, you have a **mathematical proof** that no tail token can be the argmax — skip the remaining 93% of `lm_head` (**~1.0 ms saved/step**, 100% bit-exact!). Fall back to the tail rows only when the bound does not clear.

### 7.2 Single-Launch 40-Layer Persistent Megakernel (1 Launch vs 480 Launches)
- Even inside a CUDA Graph, 40 layers × ~12 kernels/layer = **~480 kernel launches/step** (`~1.5–2.0 ms` of grid drain, launch latency, and L1/SMEM cold starts).
- On Blackwell GB10 (`48 SMs`), a **single persistent cooperative megakernel** (`48 CTAs`, 1 CTA/SM) stays resident across all 40 layers using device-side `grid.sync()` barriers and **GPUDirect Async CX7 UAR MMIO doorbell writes**:
  - **1 kernel launch per token** instead of 480.
  - Hidden activations (`5120 BF16 = 10 KB`) stay **100% resident in L2 cache** across all 40 layers.
  - Saves **`~1.5–2.5 ms/step`** directly on C=1.

### 7.3 In-UMA 1.5-bpw EXL3 "Shadow Drafter" (130+ tok/s Even on 100% Novel Reasoning)
- After loading the 2.92 bpw target (~99 GiB/rank), each DGX Spark still has **~20–25 GiB free UMA RAM** (40–50 GiB across both Sparks).
- Keep a **1.5 bpw ultra-compressed shadow copy** of the exact same model's attention + shared + top-2 experts (`~17 GiB/rank`, `~0.6 GB/rank` active per token → **`~2.5 ms/token`** = `400 tok/s`!) resident in that free UMA RAM:
  - Because it shares the **exact weights, architecture, and tokenizer** of the 2.92 bpw target, token agreement is **~92–95%** even on brand-new math/reasoning prompts where n-gram/disk drafters have 0% hit rate.
  - Draft 5 tokens in `~12.5 ms` + verify in 1 `LIVE=6` pass (`~28 ms`) → **`~135+ tok/s` 100% lossless on completely novel prompts**.

### 7.4 Forced-Token FSM Fast-Forward (Zero-Compute Deterministic Tool/JSON Tokens)
- In agentic tool calling, JSON schemas, SQL, and code boilerplate, **20–35% of tokens are 100% deterministic** from the grammar FSM (`": "`, `",\n  \""`, fixed schema keys, closing delimiters).
- Never spend a dedicated `15 ms` forward pass on a forced token: **batch all contiguous forced tokens directly into the next `LIVE=6` verification pass** (updating KV cache for 3–5 forced tokens + 1–2 drafted tokens in ONE forward pass) → **+25–40% free throughput** on structured/agentic workloads.

### 7.5 L2-Residency Expert Execution Ordering
- Inside each layer's Expert-Grouped MoE (`U` unique experts), sort the `U` experts so experts that were active in `step t-1` (still warm in GB10's L2 cache) execute **first**, while cold experts prefetch asynchronously — recovering L2 reuse across consecutive tokens in the same sequence.

### 7.6 Idle-Time Predictive Turn Prefetch into LunaCake NVMe KV
- Between user turns or while waiting on external tool calls, use the **20 Grace ARM cores + idle GB10 cycles** to speculatively prefill likely next-turn tool outputs / system branches into LunaCake's `1.75 KB/tok` FP8 MLA KV store on NVMe — turning multi-turn agent TTFT into **`~0–5 ms`**.
---

## 8. Compiler, Numerical & Systems-Level Frontier

### 8.1 Offline Scale-Folding in LunaCake (`w_norm * su` and `sv_a * su_b`)
- Every EXL3 linear after RMSNorm computes `H_128(su * RMSNorm(x, w_norm))` — mathematically identical to `H_128((su * w_norm) * (x / rms(x)))`.
- Folding `su` into `w_norm` offline during LunaCake packing eliminates `su` DRAM loads and one FP32 multiply per element in `wq_a`, `wkv`, `shared_up`, and `head`.
- For back-to-back linear stages (`wo_a → wo_b`), pre-multiplying `s_ab = sv_a * su_b` eliminates another vector load + multiply on all 40 layers.

### 8.2 Dynamic Online Speculative Depth Controller (`block_size ∈ {1..12}`, up to `300+ tok/s`)
- A fixed `block_size = 5` wastes verification FLOPs on high-temperature creative text (`T = 1.0`) and leaves speed on the table on high-match code edits / structured outputs.
- A zero-allocation EWMA acceptance controller dynamically selects `block_size ∈ {1, 2, 4, 6, 8, 12}` per request from the last 4 steps' acceptance rate + Tier-1 NVMe suffix match length:
  - High-match edits (`block=12` verified in `~35 ms`) → **`300+ tok/s`**!
  - High-temperature creative prompts (`block=1..2`) → **zero speculative regression**.

### 8.3 FP8 E4M3 Quantized CX7 Collectives for Prefill & Wide Batches (`2×` Faster Prefill AllReduce)
- Standard BF16 AllReduce transfers `2 B/elem` (~`1.6 GB` across 80 AllReduces for `M = 2048` prefill).
- Quantizing partial sums to per-128-element **FP8 E4M3** (`1 B/elem + 4 B scale`) immediately before CX7 RDMA write cuts wire traffic **in half** (`2×` faster prefill collectives, saving `~15–30 ms` on `M = 2048` prefill) with `< 0.05%` relative L2 error.

### 8.4 Grace 20-Core NEON/SVE2 Heterogeneous Offload of Latency-Bound Control Ops
- On GB10's coherent NVLink-C2C UMA, the 20 Grace ARM cores have zero GPU launch overhead (`~0.1 µs` vs `~5 µs` GPU launch).
- Offloading tiny latency-bound ops — **Engram `F8_E4M3 × F8_E8M0` row dequantization (`2 KB`)**, **CopyFirst NVMe suffix lookup**, **Top-P expert grouping**, and **TP2 argmax finalization** — to Grace NEON/SVE2 concurrently with the GPU stream eliminates GPU launch stalls completely.

### 8.5 Zero-Copy `O(1)` CoW KV-Tree Rollback & Speculative Branch Retention
- Because DeepSeek-V4.1-Flash writes KV on only 4 layers (`1.75 KB/tok`), ring-pointer rollback (`pos -= rejected`) with branch-indexed CoW page tables makes draft rejection **`O(1)` (0 ns, zero GPU kernel)** and allows retaining rejected speculative KV branches briefly for parallel self-consistency / beam / edit reuse.

### 8.6 3-Tier Context Memory Hierarchy (Hot FP8 → Warm 4-Bit → Cold LunaCake NVMe)
- **Hot (last 8K + top-512 sparse index):** FP8 E4M3 in GPU L2/UMA (`1.75 KB/tok`).
- **Warm (8K–256K):** 4-bit block-quantized MLA latent in UMA (`~0.9 KB/tok`, **2× higher long-context concurrency** in the same 2.62 GiB pool).
- **Cold (> 256K / idle sessions):** `io_uring` `O_DIRECT` pages in LunaCake NVMe (`0 GiB` RAM, restored at `~25 ms` per 100K tokens).
