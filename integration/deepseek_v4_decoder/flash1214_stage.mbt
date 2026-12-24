///|
/// Immutable 40-layer DeepSeek-V4.1-Flash-1214 TP2 stage & AOT kernel plan.
/// Combines EXL3 1.7.1 `mul1` mixed-rate projections (2.5/3.0/5.0/6.0 bpw),
/// dynamic Top-P MoE routing (`EXPERT_TOPP=0.85`), 1.5M shared FP8 MLA KV pool
/// across the 4 KV-source layers `[2, 8, 14, 20]` (`~2.62 GiB/rank`), and
/// zero-copy per-rank external Engram tables (`layers [1, 14]`).
pub struct Flash1214Tp2StagePlan {
  priv spec : @spec.DeepSeekV4ModelSpec
  priv rank : Int32
  priv world_size : Int32
  priv max_rows : Int32
  priv pool_tokens : Int32
  priv parallel_streams : Int32
  priv expert_top_p : Double
  priv engram : @engram.ExternalEngramPlan
}

///|
pub fn Flash1214Tp2StagePlan::new(
  spec : @spec.DeepSeekV4ModelSpec,
  rank~ : Int32,
  world_size~ : Int32 = 2,
  max_rows~ : Int32 = 6,
  pool_tokens~ : Int32 = 1572864,
  parallel_streams~ : Int32 = 4,
  expert_top_p~ : Double = 0.85,
  engram_bytes_per_rank~ : Int64 = 101378319776L,
) -> Flash1214Tp2StagePlan raise {
  guard spec.profile() == Flash1214 &&
    rank >= 0 &&
    rank < world_size &&
    max_rows > 0 &&
    max_rows <= 8 &&
    parallel_streams > 0 &&
    parallel_streams <= 8 else {
    raise @precision.PrecisionPlanError::IllegalPlacement
  }
  {
    spec,
    rank,
    world_size,
    max_rows,
    pool_tokens,
    parallel_streams,
    expert_top_p,
    engram: @engram.ExternalEngramPlan::deepseek_v41_flash_1214(
      rank~,
      world_size~,
      shard_bytes_per_rank=engram_bytes_per_rank,
      zero_copy_mmap=true,
    ),
  }
}

///|
/// Total per-rank EXL3 `mul1` weight bytes across all 40 decoder layers.
pub fn Flash1214Tp2StagePlan::exl3_weight_bytes(self : Self) -> Int64 {
  let mut total = 0L
  for layer = 0; layer < self.spec.layer_count(); layer = layer + 1 {
    for
      b in @dsv4_weights.exl3_layer_expert_bindings(
        self.spec,
        layer_index=layer,
        rank=self.rank,
        world_size=self.world_size,
      ) {
      total += b.trellis_bytes()
    }
    for
      b in @dsv4_weights.exl3_layer_attention_bindings(
        self.spec,
        layer_index=layer,
      ) {
      total += b.trellis_bytes()
    }
  }
  total
}

///|
/// Replicated FP8 E4M3 MLA KV pool bytes across the 4 KV-source layers
/// `[2, 8, 14, 20]`: `(512 B fp8 + 16 B scales + 128 B rope) * 4 layers ≈ 2.62 GiB`
/// for 1,572,864 tokens (`1,790 B/token` with page metadata).
pub fn Flash1214Tp2StagePlan::fp8_kv_pool_bytes(self : Self) -> Int64 {
  let kv_layers = 4L
  let per_token_per_layer = 512L + 16L + 128L
  self.pool_tokens.to_int64() * kv_layers * per_token_per_layer
}

///|
pub fn Flash1214Tp2StagePlan::engram_plan(
  self : Self,
) -> @engram.ExternalEngramPlan {
  self.engram
}

///|
pub fn Flash1214Tp2StagePlan::parallel_streams(self : Self) -> Int32 {
  self.parallel_streams
}

///|
pub fn Flash1214Tp2StagePlan::total_gpu_budget_bytes(self : Self) -> Int64 {
  self.exl3_weight_bytes() +
  self.fp8_kv_pool_bytes() +
  self.engram.gpu_budget_bytes()
}

///|
/// Emit the complete, macro-free AOT CUDA source for DeepSeek-V4.1-Flash-1214
/// TP2 execution (all EXL3 `mul1` mixed-rate projections, Top-P MoE routing,
/// and fused FP8 E4M3 MLA decode attention).
pub fn Flash1214Tp2StagePlan::aot_source_bytes(self : Self) -> Bytes {
  let h = self.spec.hidden_size()
  let m = self.spec.moe_intermediate_size()
  let m_tp = m / self.world_size
  let rows = self.max_rows
  let top_k = self.spec.experts_per_token()
  let parts : Array[Bytes] = [
    @expert_src.exl3_mul1_moe_gate_up_swiglu_source(
      symbol="dsv41_tp2_moe_gu_b3",
      hidden=h,
      intermediate_per_rank=m_tp,
      top_k~,
      split_k=4,
      trellis_words_u16=48,
    ),
    @expert_src.exl3_mul1_moe_down_source(
      symbol="dsv41_tp2_moe_down_b3",
      intermediate_per_rank=m_tp,
      hidden=h,
      top_k~,
      trellis_words_u16=48,
    ),
    @expert_src.exl3_mul1_moe_gate_up_swiglu_source(
      symbol="dsv41_tp2_moe_gu_b25",
      hidden=h,
      intermediate_per_rank=m_tp,
      top_k~,
      split_k=4,
      trellis_words_u16=40,
    ),
    @expert_src.exl3_mul1_moe_down_source(
      symbol="dsv41_tp2_moe_down_b25",
      intermediate_per_rank=m_tp,
      hidden=h,
      top_k~,
      trellis_words_u16=40,
    ),
    @expert_src.exl3_mul1_splitk_gemv_source(
      symbol="dsv41_tp2_shared_up_b5",
      rows~,
      hidden=h,
      output_dim=m_tp,
      split_k=8,
      slices=2,
      trellis_words_u16=80,
    ),
    @expert_src.exl3_mul1_gemv_source(
      symbol="dsv41_tp2_shared_down_b5",
      rows~,
      hidden=m_tp,
      output_dim=h,
      trellis_words_u16=80,
      k_groups=3,
    ),
    @expert_src.exl3_mul1_splitk_gemv_source(
      symbol="dsv41_tp2_wqa_b5",
      rows~,
      hidden=h,
      output_dim=self.spec.q_lora_rank(),
      split_k=5,
      slices=1,
      trellis_words_u16=80,
    ),
    @expert_src.exl3_mul1_gemv_source(
      symbol="dsv41_tp2_wqb_b5",
      rows~,
      hidden=self.spec.q_lora_rank(),
      output_dim=self.spec.attention_head_count() *
        self.spec.head_dimension() /
        self.world_size,
      trellis_words_u16=80,
    ),
    @expert_src.exl3_mul1_splitk_gemv_source(
      symbol="dsv41_tp2_wkv_b5",
      rows~,
      hidden=h,
      output_dim=self.spec.head_dimension(),
      split_k=8,
      slices=1,
      trellis_words_u16=80,
    ),
    @expert_src.exl3_mul1_gemv_source(
      symbol="dsv41_tp2_woa_b5",
      rows~,
      hidden=4096,
      output_dim=self.spec.o_lora_rank(),
      trellis_words_u16=80,
      k_groups=2,
      slices=4,
    ),
    @expert_src.exl3_mul1_gemv_source(
      symbol="dsv41_tp2_wob_b5",
      rows~,
      hidden=self.spec.output_group_count() *
        self.spec.o_lora_rank() /
        self.world_size,
      output_dim=h,
      trellis_words_u16=80,
      k_groups=2,
    ),
    @expert_src.exl3_mul1_gemv_source(
      symbol="dsv41_tp2_head_b6",
      rows~,
      hidden=h,
      output_dim=self.spec.vocabulary_size() / self.world_size,
      trellis_words_u16=96,
    ),
    @expert_src.exl3_mul1_prefill_gemm_source(
      symbol="dsv41_tp2_prefill_wqb_b5",
      hidden=self.spec.q_lora_rank(),
      output_dim=self.spec.attention_head_count() *
        self.spec.head_dimension() /
        self.world_size,
      trellis_words_u16=80,
    ),
    @expert_src.exl3_mul1_prefill_gemm_source(
      symbol="dsv41_tp2_prefill_wob_b5",
      hidden=self.spec.output_group_count() *
        self.spec.o_lora_rank() /
        self.world_size,
      output_dim=h,
      trellis_words_u16=80,
    ),
    @expert_src.exl3_mul1_prefill_gemm_source(
      symbol="dsv41_tp2_prefill_moe_up_b3",
      hidden=h,
      output_dim=m_tp,
      trellis_words_u16=48,
    ),
    @expert_src.exl3_mul1_prefill_gemm_source(
      symbol="dsv41_tp2_prefill_moe_dn_b3",
      hidden=m_tp,
      output_dim=h,
      trellis_words_u16=48,
    ),
    @routing_src.moe_top_p_routing_source(
      symbol="dsv41_moe_route_top_p",
      rows~,
      experts=self.spec.routed_expert_count(),
      top_k~,
      top_p=self.expert_top_p,
      route_scale=self.spec.routed_scaling_factor(),
    ),
    @sparse_src.fp8_latent_kv_codec_source(
      symbol_prefix="dsv41_mla",
      latent_dim=self.spec.head_dimension(),
      scale_granularity=128,
    ),
    @sparse_src.fp8_mla_decode_source(
      symbol="dsv41_mla_fp8_decode",
      heads=self.spec.attention_head_count() / self.world_size,
      latent_dim=self.spec.head_dimension(),
      rope_dim=self.spec.rope_head_dimension(),
      scale_granularity=128,
      page_tokens=16,
    ),
    @dsv41_core_src.deepseek_v41_core_ops_source(
      hidden=h,
      hc_mult=4,
      experts=self.spec.routed_expert_count(),
      latent_dim=self.spec.head_dimension(),
      rope_dim=self.spec.rope_head_dimension(),
      vocab_per_rank=self.spec.vocabulary_size() / self.world_size,
    ),
  ]
  let mut out = b""
  for i, p in parts {
    out = if i == 0 { p } else { out + b"\n" + p }
  }
  out
}
