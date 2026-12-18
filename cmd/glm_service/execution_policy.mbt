///|
/// Startup selection only: these are existing numerical/physical IR values,
/// not an alternative compiler or a benchmark-driven runtime policy.
priv struct ExecutionPolicy {
  recurrent : @precision.RecurrentEvaluationLaw
  staging : @matrix.MatrixStaging
  sparse_staging : @matrix.MatrixStaging
  sparse_row_reuse : @matrix.MatrixRowReuse?
  recurrent_tile_rows : Int32
  recurrent_reuse_minimum_inner : Int32
  compact_logits : Bool
  draft_int8 : Bool
  draft_local_q4 : Bool
  draft_sharded_q4 : Bool
  transport : @matrix.ExpertTransport
  scale_partitions : Int32
  moe_reduction : @precision.MoeReductionPlacement
  tensor_publication : @precision.ProjectionPublication
  send_shard_first : Bool
  replay_tail : Bool
  exact_capacity_replay : Bool
  collective_window_sites : Int32
  read_ahead_bytes : Int32?
  verification : VerificationPolicy?
}

///|
fn execution_policy(j : Json) -> ExecutionPolicy raise {
  guard j is Object(fields) else { fail("expected service object") }
  let recurrent : @precision.RecurrentEvaluationLaw = match
    fields.get("recurrent_evaluation") {
    None | Some(String("ordered-token-f32")) => OrderedTokenFloat32
    Some(String("chunk-triangular-f32")) => ChunkTriangularFloat32
    _ => fail("unsupported recurrent_evaluation")
  }
  let staging : @matrix.MatrixStaging = match fields.get("projection_staging") {
    None | Some(String("synchronous")) => Synchronous
    Some(String("buffered-k32")) => Buffered(inner_tile=32)
    Some(String("synchronous-k64")) => SynchronousTiles(inner_tile=64)
    _ => fail("unsupported projection_staging")
  }
  let recurrent_tile_rows = match fields.get("recurrent_projection_tile_rows") {
    None | Some(Number(16.0, ..)) => 16
    Some(Number(32.0, ..)) if staging is (Synchronous | SynchronousTiles(_)) =>
      32
    _ => fail("unsupported recurrent_projection_tile_rows")
  }
  let transport : @matrix.ExpertTransport = match
    fields.get("expert_transport") {
    None | Some(String("packed-rows")) => PackedRows
    Some(String("warp-pairs")) => PackedWarpPairs
    Some(String("bf16-mma")) => PackedBf16Mma
    Some(String("bf16-direct")) => IndexedRows
    Some(String("token-pairs")) => PackedTokenPairs
    Some(String("bulk-tiles-128x2x48")) =>
      PackedBulkTiles(columns=128, consumer_teams=2, workers=48)
    _ => fail("unsupported expert_transport")
  }
  let recurrent_reuse_minimum_inner = match
    fields.get("recurrent_reuse_minimum_inner") {
    None => 0
    Some(Number(n, ..)) if n >= 0.0 &&
      n <= 1073741760.0 &&
      n.to_int().to_double() == n => n.to_int()
    _ => fail("invalid recurrent reuse envelope")
  }
  let sparse_staging : @matrix.MatrixStaging = match
    fields.get("sparse_projection_staging") {
    None => staging
    Some(
      {
        "kind": "workset-bounded-synchronous",
        "inner_tile": Number(k, ..),
        "maximum_weight_bytes": Number(bytes, ..),
        "maximum_tiles": Number(tiles, ..),
        ..
      },
    ) => {
      guard (k == 32.0 || k == 64.0 || k == 128.0) &&
        bytes >= 1.0 &&
        bytes <= 2147483647.0 &&
        bytes.to_int().to_double() == bytes &&
        tiles >= 1.0 &&
        tiles <= 2147483647.0 &&
        tiles.to_int().to_double() == tiles else {
        fail("invalid sparse staging resource envelope")
      }
      WorksetBoundedTiles(
        inner_tile=k.to_int(),
        maximum_weight_bytes=bytes.to_int().to_int64(),
        maximum_tiles=tiles.to_int(),
      )
    }
    _ => fail("unsupported sparse_projection_staging")
  }
  let scale_partitions = match fields.get("expert_scale_partitions") {
    None | Some(Number(1.0, ..)) => 1
    Some(Number(32.0, ..)) => 32
    _ => fail("unsupported expert_scale_partitions")
  }
  let sparse_row_reuse = match fields.get("sparse_projection_row_reuse") {
    None => None
    Some(
      {
        "minimum_rows": Number(r, ..),
        "minimum_inner": Number(k, ..),
        "wide_inner": Number(w, ..),
        "wide_tile": Number(t, ..),
        "fragment_inner"? : fragment_inner,
        "fragment_columns"? : fragment_columns,
        ..
      },
    ) => {
      for n in [r, k, w, t] {
        guard n >= 0.0 && n <= 1073741760.0 && n.to_int().to_double() == n else {
          fail("invalid sparse row ownership envelope")
        }
      }
      Some(
        @matrix.MatrixRowReuse::new(
          minimum_rows=r.to_int(),
          minimum_inner=k.to_int(),
          wide_inner=w.to_int(),
          wide_tile=t.to_int(),
          fragment_inner?=match fragment_inner {
            None => None
            Some(Number(k, ..)) if k >= 64.0 &&
              k <= 1073741760.0 &&
              k.to_int().to_double() == k => Some(k.to_int())
            _ => fail("invalid fragment pipeline inner envelope")
          },
          fragment_columns=match fragment_columns {
            None => 4096
            Some(Number(n, ..)) if n >= 1.0 &&
              n <= 1073741760.0 &&
              n.to_int().to_double() == n => n.to_int()
            _ => fail("invalid fragment pipeline column envelope")
          },
        ),
      )
    }
    _ => fail("unsupported sparse_projection_row_reuse")
  }
  let moe_reduction : @precision.MoeReductionPlacement = match
    fields.get("moe_reduction") {
    None | Some(String("expert-partials-f32")) => ExpertPartialsFloat32
    Some(String("local-combined-bf16")) => LocalCombinedBFloat16
    Some(String("local-combined-f32")) => LocalCombinedFloat32
    _ => fail("unsupported moe_reduction")
  }
  let tensor_publication : @precision.ProjectionPublication = match
    fields.get("projection_reduction") {
    None | Some(String("f32-before-round")) => ReduceFloat32BeforeRound
    Some(String("bf16-after-round")) => ReduceBFloat16AfterRound
    _ => fail("unsupported projection_reduction")
  }
  let exact_capacity_replay = match fields.get("collective_replay") {
    None | Some(String("decode-only")) => false
    Some(String("exact-capacity")) => true
    _ => fail("unsupported collective_replay")
  }
  let read_ahead_bytes = match fields.get("recurrent_read_ahead_bytes") {
    None => None
    Some(Number(n, ..)) if n >= 0.0 &&
      n <= 2147483632.0 &&
      n.to_int().to_double() == n &&
      n.to_int() % 16 == 0 => Some(n.to_int())
    _ => fail("recurrent_read_ahead_bytes must be a nonnegative multiple of 16")
  }
  let collective_window_sites = match fields.get("collective_window_sites") {
    None => 0
    Some(Number(n, ..)) if n >= 1.0 &&
      n <= 2147483647.0 &&
      n.to_int().to_double() == n &&
      exact_capacity_replay => n.to_int()
    _ =>
      fail(
        "collective_window_sites requires exact replay and a positive integer",
      )
  }
  let verification = verification_policy(fields.get("verification"))
  let replay_tail = json_optional_bool(j, "replay_mtp_tail")
  if replay_tail &&
    !(verification is Some(p) &&
    p.strategy == "mtp" &&
    p.retain_first &&
    p.maximum_rows == 3) {
    fail("replay_mtp_tail requires retained three-row MTP")
  }
  let draft_int8 = json_optional_bool(j, "draft_int8")
  let draft_sharded_q4 = json_optional_bool(j, "draft_sharded_q4")
  let send_shard_first = json_optional_bool(j, "send_shard_first")
  if send_shard_first && !draft_sharded_q4 {
    fail("send_shard_first requires sharded Q4")
  }
  if draft_sharded_q4 &&
    (draft_int8 || !(verification is Some(p) && p.strategy == "mtp")) {
    fail("sharded Q4 requires MTP and excludes INT8")
  }
  if transport is (IndexedRows | PackedBf16Mma) && scale_partitions != 1 {
    fail("direct BF16 has no activation scale partitions")
  }
  let draft_local_q4 = json_optional_bool(j, "draft_local_q4")
  if draft_local_q4 &&
    (
      draft_int8 ||
      draft_sharded_q4 ||
      !(verification is Some(v) && v.strategy == "mtp")
    ) {
    fail("local Q4 requires exclusive MTP vocabulary ownership")
  }
  let compact_logits = json_optional_bool(j, "compact_logits")
  if draft_int8 && !(verification is Some(v) && v.strategy == "mtp") {
    fail("draft_int8 requires an MTP proposal head")
  }
  let transport = if !(transport is (IndexedRows | PackedBf16Mma)) &&
    verification is Some(p) &&
    p.adaptive() {
    guard !fields.contains("expert_transport") || transport == PackedTokenPairs else {
      fail("adaptive MTP requires token-pairs and a matching AOT module")
    }
    @matrix.PackedTokenPairs
  } else {
    transport
  }
  if transport == PackedTokenPairs && scale_partitions != 1 {
    fail("token-pairs uses one maximum per token")
  }
  if verification is Some(p) &&
    p.retain_first &&
    (exact_capacity_replay || recurrent is ChunkTriangularFloat32) {
    fail(
      "retained pairs require ordered recurrence and a dedicated replay bucket",
    )
  }
  {
    recurrent,
    staging,
    sparse_staging,
    sparse_row_reuse,
    recurrent_tile_rows,
    recurrent_reuse_minimum_inner,
    compact_logits,
    draft_int8,
    draft_local_q4,
    draft_sharded_q4,
    transport,
    scale_partitions,
    moe_reduction,
    tensor_publication,
    send_shard_first,
    replay_tail,
    exact_capacity_replay,
    collective_window_sites,
    read_ahead_bytes,
    verification,
  }
}

///|
fn ExecutionPolicy::description(self : Self) -> String {
  let recurrent = match self.recurrent {
    OrderedTokenFloat32 => "ordered-token-f32"
    ChunkTriangularFloat32 => "chunk-triangular-f32"
  }
  let staging = match self.staging {
    Synchronous => "synchronous"
    SynchronousTiles(inner_tile~) => "synchronous-k\{inner_tile}"
    WorksetBoundedTiles(inner_tile~, maximum_weight_bytes~, maximum_tiles~) =>
      "bounded-synchronous-k\{inner_tile}-bytes\{maximum_weight_bytes}-tiles\{maximum_tiles}"
    Buffered(inner_tile~) => "buffered-k\{inner_tile}"
    FragmentPipeline(row_tile~) => "fragment-pipeline-m\{row_tile}"
  }
  let proposal = self.verification.map(v => v.strategy).unwrap_or("off")
  "compact_logits=\{self.compact_logits} draft_local_q4=\{self.draft_local_q4} draft_sharded_q4=\{self.draft_sharded_q4} draft_int8=\{self.draft_int8} recurrent=\{recurrent} projection_staging=\{staging} recurrent_projection_tile_rows=\{self.recurrent_tile_rows} recurrent_reuse_minimum_inner=\{self.recurrent_reuse_minimum_inner} sparse_projection_staging=\{Repr(self.sparse_staging)} sparse_projection_row_reuse=\{Repr(self.sparse_row_reuse)} expert_transport=\{Repr(self.transport)} expert_scale_partitions=\{self.scale_partitions} moe_reduction=\{Repr(self.moe_reduction)} projection_reduction=\{Repr(self.tensor_publication)} exact_capacity_replay=\{self.exact_capacity_replay} collective_window_sites=\{self.collective_window_sites} read_ahead=\{Repr(self.read_ahead_bytes)} proposal=\{proposal} retain_first=\{self.paired()}"
}

///|
fn ExecutionPolicy::paired(self : Self) -> Bool {
  self.verification is Some(p) && p.retain_first
}

///|
fn ExecutionPolicy::replay(
  self : Self,
  capacity : Int32,
) -> @parallel.ReplayPolicy {
  if self.verification is Some(p) &&
    p.retain_first &&
    capacity >= p.maximum_rows {
    if (p.dynamic || self.replay_tail) &&
      p.strategy == "mtp" &&
      p.maximum_rows > 2 {
      CaptureRangeCollectives(p.maximum_rows)
    } else {
      CaptureExactCollectives(p.maximum_rows)
    }
  } else if self.exact_capacity_replay && capacity > 1 {
    if self.collective_window_sites > 0 {
      CaptureWindowedCollectives(capacity, self.collective_window_sites)
    } else {
      CaptureExactCollectives(capacity)
    }
  } else {
    CaptureDecodeCollectives
  }
}

///|
test "exact prefill replay is explicit and does not change numerical choices" {
  assert_eq(execution_policy({}).read_ahead_bytes, None)
  assert_eq(
    execution_policy({ "recurrent_read_ahead_bytes": 0 }).read_ahead_bytes,
    Some(0),
  )
  assert_eq(
    execution_policy({ "recurrent_read_ahead_bytes": 2097152 }).read_ahead_bytes,
    Some(2097152),
  )
  assert_true(execution_policy({}).replay(64) is CaptureDecodeCollectives)
  let p = execution_policy({ "collective_replay": "exact-capacity" })
  assert_true(p.replay(64) is CaptureExactCollectives(64))
  assert_true(p.replay(1) is CaptureDecodeCollectives)
  assert_true(p.tensor_publication is ReduceFloat32BeforeRound)
  assert_true(p.description().contains("exact_capacity_replay=true"))
}

///|
test "HTTP execution defaults preserve the validated numerical and physical plan" {
  let p = execution_policy({})
  assert_true(p.recurrent is OrderedTokenFloat32)
  assert_true(p.staging is Synchronous)
  assert_eq(p.sparse_staging, p.staging)
  assert_true(p.transport is PackedRows)
  assert_eq(p.scale_partitions, 1)
  assert_eq(p.moe_reduction, ExpertPartialsFloat32)
  assert_eq(p.tensor_publication, ReduceFloat32BeforeRound)
}

///|
test "sparse projection workset selection is independent of fused recurrent scratch" {
  let p = execution_policy({
    "sparse_projection_staging": {
      "kind": "workset-bounded-synchronous",
      "inner_tile": 128,
      "maximum_weight_bytes": 16777216,
      "maximum_tiles": 192,
    },
  })
  assert_true(p.staging is Synchronous)
  assert_true(
    p.sparse_staging
    is WorksetBoundedTiles(
      inner_tile=128,
      maximum_weight_bytes=16777216L,
      maximum_tiles=192,
    ),
  )
  assert_true(
    p.description().contains("sparse_projection_staging=WorksetBoundedTiles"),
  )
  for bytes in [0.0, -1.0, 1.5] {
    try
      execution_policy({
        "sparse_projection_staging": {
          "kind": "workset-bounded-synchronous",
          "inner_tile": 128,
          "maximum_weight_bytes": bytes,
          "maximum_tiles": 192,
        },
      })
    catch {
      _ => ()
    } noraise {
      _ => fail("invalid physical workset")
    }
  }
}

///|
test "HTTP compiler alternatives compose independently without implicit selection" {
  assert_true(
    execution_policy({ "expert_transport": "warp-pairs" }).transport
    is PackedWarpPairs,
  )
  let scales = execution_policy({ "expert_scale_partitions": 32 })
  assert_eq(scales.scale_partitions, 32)
  assert_true(scales.transport is PackedRows)
  assert_true(scales.staging is Synchronous)
  assert_true(scales.recurrent is OrderedTokenFloat32)
  let bulk = execution_policy({ "expert_transport": "bulk-tiles-128x2x48" })
  assert_true(
    bulk.transport is PackedBulkTiles(columns=128, consumer_teams=2, workers=48),
  )
  assert_eq(bulk.scale_partitions, 1)
  let all = execution_policy({
    "expert_scale_partitions": 32,
    "expert_transport": "bulk-tiles-128x2x48",
    "projection_staging": "buffered-k32",
    "recurrent_evaluation": "chunk-triangular-f32",
    "moe_reduction": "local-combined-bf16",
    "projection_reduction": "bf16-after-round",
  })
  assert_true(all.recurrent is ChunkTriangularFloat32)
  assert_eq(all.moe_reduction, LocalCombinedBFloat16)
  assert_eq(all.tensor_publication, ReduceBFloat16AfterRound)
  assert_true(all.staging is Buffered(inner_tile=32))
  assert_true(all.description().contains("expert_scale_partitions=32"))
}

///|
test "unknown execution choices cannot silently use the serving baseline" {
  let cases : Array[Json] = [
    { "expert_scale_partitions": 0 },
    { "expert_scale_partitions": 31.5 },
    { "expert_scale_partitions": "32" },
    { "expert_transport": "automatic" },
    { "projection_staging": "buffered-k128" },
    { "recurrent_evaluation": "automatic" },
    { "moe_reduction": "automatic" },
    { "recurrent_read_ahead_bytes": 17 },
    { "recurrent_read_ahead_bytes": -16 },
    { "projection_reduction": "automatic" },
    { "send_shard_first": true },
    { "replay_mtp_tail": true },
    { "collective_replay": "automatic" },
    { "collective_window_sites": 16 },
    { "collective_replay": "exact-capacity", "collective_window_sites": 0 },
    { "collective_replay": "exact-capacity", "collective_window_sites": 1.5 },
  ]
  for value in cases {
    try execution_policy(value) catch {
      _ => ()
    } noraise {
      _ => fail("unsupported execution choice accepted")
    }
  }
}

///|
test "bounded graph horizon is explicit and independent of arithmetic" {
  let p = execution_policy({
    "collective_replay": "exact-capacity",
    "collective_window_sites": 16,
  })
  assert_true(p.replay(64) is CaptureWindowedCollectives(64, 16))
  assert_true(p.replay(1) is CaptureDecodeCollectives)
  assert_true(p.tensor_publication is ReduceFloat32BeforeRound)
}
