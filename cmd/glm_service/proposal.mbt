///|
/// Single-stream experimental heads on rank zero. The decoder owns the target
/// tables. This owner releases its launch queues before those tables and
/// releases its tap module only after the decoder graphs have been drained.
priv struct ProposalHead {
  target_rows : Int32
  strategy : String
  draft_int8 : Bool
  send_shard_first : Bool
  local_q4 : Bool
  clock : @clock.MonotonicClock
  mut shard_ms : UInt64
  mut wait_ms : UInt64
  mut send_ms : UInt64
  mut shard_calls : Int32
  shard : ProposalShard?
  context : @device.Context
  aot : @device.Module
  allocations : Array[@device.Allocation]
  functions : Array[@device.Function]
  launches : Array[@device.OrderedKernelLaunch]
  queues : Array[@device.OrderedKernelExecutor]
  host : FixedArray[Byte]
  mut used : Int64
  mut through : Int32
  mut taps : @device.Allocation?
  mut control : @device.Allocation?
  mut result : @device.Allocation?
}

///|
fn draft_budget(strategy : String) -> Int64 {
  match strategy {
    "mtp" => 5120L * 1048576L
    "dflash2" => 2944L * 1048576L
    _ => 0L
  }
}

///|
fn create_head(
  plan : ServicePlan,
  ordinal : Int32,
  context : @device.Context,
  kernels : @approved_fs.ApprovedRoot,
) -> ProposalHead? raise {
  guard (ordinal == 0 || plan.execution.draft_sharded_q4) &&
    plan.execution.verification is Some(v) &&
    v.strategy != "lookup" else {
    return None
  }
  let aot = context.load_module(
    read_bounded(kernels, "proposal.cubin", plan.reserve / 8L),
  )
  let h = ProposalHead::{
    target_rows: plan.rows,
    strategy: v.strategy,
    draft_int8: plan.execution.draft_int8,
    send_shard_first: plan.execution.send_shard_first,
    local_q4: plan.execution.draft_local_q4,
    clock: @clock.MonotonicClock::system(),
    shard_ms: 0UL,
    wait_ms: 0UL,
    send_ms: 0UL,
    shard_calls: 0,
    shard: if plan.execution.draft_sharded_q4 {
      Some(ProposalShard::new())
    } else {
      None
    },
    context,
    aot,
    allocations: [],
    functions: [],
    launches: [],
    queues: [],
    host: FixedArray::make(148, b'\x00'),
    used: 0L,
    through: 0,
    taps: None,
    control: None,
    result: None,
  }
  errdefer h.close()
  h.control = Some(h.alloc(148L))
  h.result = Some(h.alloc(32L))
  if v.strategy == "dflash2" {
    h.taps = Some(h.alloc(32L * 20480L * 2L))
  }
  Some(h)
}

///|
fn ProposalHead::alloc(self : Self, n : Int64) -> @device.Allocation raise {
  guard n > 0L && n <= draft_budget(self.strategy) - self.used else {
    fail("proposal exceeds device budget")
  }
  let a = self.context.allocate(n)
  self.allocations.push(a)
  self.used += n
  a
}

///|
fn ProposalHead::close(self : Self) -> Unit raise {
  for q in self.queues.rev() {
    q.abort()
    q.close()
  }
  for fnc in self.functions.rev() {
    fnc.close()
  }
  for a in self.allocations.rev() {
    a.close()
  }
  self.aot.close()
}

///|
fn ProposalHead::launch(
  self : Self,
  name : String,
  x : Int32,
  y : Int32,
  args : ArrayView[@device.Allocation],
  threads~ : Int32 = 256,
  offsets~ : ArrayView[(Int32, Int64)] = [],
) -> @device.OrderedKernelLaunch raise {
  let func = self.aot.load_function(@utf8.encode("lf_" + name))
  self.functions.push(func)
  let inputs = []
  for i, a in args {
    let mut offset = 0L
    for (slot, start) in offsets {
      if slot == i {
        offset = start
      }
    }
    inputs.push(
      @device.KernelArgument::device_region(
        a,
        offset~,
        byte_count=a.byte_count() - offset,
        alignment=2L,
      ),
    )
  }
  @device.OrderedKernelLaunch::new(
    func,
    @device.KernelLaunchDimensions::new(
      grid_x=x,
      grid_y=y,
      grid_z=1,
      block_x=threads,
      block_y=1,
      block_z=1,
      shared_memory_bytes=0,
    ),
    @device.KernelArguments::new(inputs),
  )
}

///|
fn ProposalHead::tap(
  self : Self,
  index : Int32,
  x : @device.Allocation,
  counts : @device.Allocation,
) -> @device.OrderedKernelLaunch? raise {
  guard self.taps is Some(out) else { return None }
  for i, layer in [5, 14, 24, 33, 42] {
    if layer == index {
      return Some(
        self.launch("tap", 16, 32, [x, out, counts], offsets=[
          (1, i.to_int64() * 8192L),
        ]),
      )
    }
  }
  None
}

///|
fn ProposalHead::op(
  self : Self,
  name : String,
  x : Int32,
  y : Int32,
  args : ArrayView[@device.Allocation],
  threads~ : Int32 = 256,
  offsets~ : ArrayView[(Int32, Int64)] = [],
) -> Unit raise {
  self.launches.push(self.launch(name, x, y, args, threads~, offsets~))
}

///|
fn ProposalHead::mv(
  self : Self,
  w : DraftWeights,
  key : String,
  n : Int32,
  k : Int32,
  input : @device.Allocation,
  output : @device.Allocation,
  rows : Int32,
  offset~ : Int64 = 0L,
) -> Unit raise {
  guard n % 8 == 0 &&
    input.byte_count() - offset >= 2L * rows.to_int64() * k.to_int64() &&
    output.byte_count() >= 2L * rows.to_int64() * n.to_int64() else {
    fail("draft matrix shape")
  }
  let weight = self.weight(w, key, [n.to_int64(), k.to_int64()])
  let ingest = rows == 32 && self.strategy == "mtp"
  self.op(
    if ingest {
      "ingest\{k}"
    } else {
      "mv\{k}"
    },
    n / 8,
    if ingest {
      1
    } else {
      rows
    },
    [weight, input, output, self.control.unwrap()],
    offsets=[(1, offset)],
  )
}

///|
fn ProposalHead::rms(
  self : Self,
  w : DraftWeights,
  key : String,
  n : Int32,
  input : @device.Allocation,
  output : @device.Allocation,
  rows : Int32,
) -> Unit raise {
  self.op("rms\{n}", rows, 1, [
    input,
    self.weight(w, key, [n.to_int64()]),
    output,
    self.control.unwrap(),
  ])
}

///|
fn ProposalHead::seal(self : Self, stream : @device.Stream) -> Unit raise {
  self.queues.push(
    self.context.create_ordered_kernel_executor(
      stream,
      self.launches,
      policy=OrderedKernelCaptureRequired,
    ),
  )
  self.launches.clear()
}

///|
fn ProposalHead::bind(
  self : Self,
  w : DraftWeights,
  stage : @glm.GlmDecoderStage,
  stream : @device.Stream,
) -> Unit raise {
  let (embed, norm, lo) = stage.proposal_tables()
  guard lo.byte_count() == 77440L * 8192L &&
    embed.byte_count() == 154880L * 8192L &&
    norm.byte_count() == 8192L else {
    fail("GLM proposal requires contiguous TP2 tables")
  }
  if self.shard is Some(_) {
    let (words, params) = self.pack_shard(lo, stream)
    self.bind_mtp(
      w,
      stream,
      stage.output_residual(),
      embed,
      norm,
      words,
      params,
    )
    return
  }
  let upper_slot = self.allocations.length()
  let hi = self.alloc(lo.byte_count())
  w.copy(
    self.context,
    "lm_head.weight",
    "BF16",
    [154880L, 4096L],
    hi,
    0L,
    upper_half=true,
  )
  if self.local_q4 {
    let (packed, scales) = self.pack_shard(lo, stream, upper=hi)
    let bytes = hi.byte_count()
    hi.close()
    ignore(self.allocations.remove(upper_slot))
    self.used -= bytes
    self.bind_mtp(
      w,
      stream,
      stage.output_residual(),
      embed,
      norm,
      packed,
      scales,
    )
  } else if self.draft_int8 {
    // This runs before the expert bank is allocated. The temporary upper
    // half is retired here. The target's original table remains read-only.
    let packed = self.alloc(lo.byte_count())
    let scales = self.alloc(154880L * 4L)
    let prepare = self.aot.load_function(@utf8.encode("lf_pack_vocab8"))
    self.functions.push(prepare)
    prepare.launch_synchronous(
      @device.KernelLaunchDimensions::new(
        grid_x=154880,
        grid_y=1,
        grid_z=1,
        block_x=256,
        block_y=1,
        block_z=1,
        shared_memory_bytes=0,
      ),
      @device.KernelArguments::new(
        [lo, hi, packed, scales].map(a => {
          @device.KernelArgument::device_region(
            a,
            offset=0L,
            byte_count=a.byte_count(),
            alignment=4L,
          )
        }),
      ),
      stream,
    )
    let bytes = hi.byte_count()
    hi.close()
    ignore(self.allocations.remove(upper_slot))
    self.used -= bytes
    self.bind_mtp(
      w,
      stream,
      stage.output_residual(),
      embed,
      norm,
      packed,
      scales,
    )
  } else if self.strategy == "mtp" {
    self.bind_mtp(w, stream, stage.output_residual(), embed, norm, lo, hi)
  } else {
    self.bind_flash(w, stream, embed, lo, hi)
  }
  if !self.launches.is_empty() {
    self.seal(stream)
  }
}

///|
fn launch_head(q : @device.OrderedKernelExecutor) -> Unit raise {
  q.launch_captured()
  q.record_completion()
}

///|
fn finish_head(q : @device.OrderedKernelExecutor) -> Unit raise {
  q.wait_completion()
  q.reset()
}

///|
/// Consume only the last *physical* target frame. On rollback its taps have
/// already been overwritten by replay. Cached scheduler receipts do not write
/// the ring. The first prefill of a new request hides all previous entries.
async fn ProposalHead::advance(
  self : Self,
  peer : @socket.Tcp,
  history : Array[Int32],
  position : Int32,
  out : Array[Int32],
  limit : Int32,
) -> Int32 {
  if position == 0 {
    self.through = 0
    self.shard_ms = 0UL
    self.wait_ms = 0UL
    self.send_ms = 0UL
    self.shard_calls = 0
    return 0
  }
  if self.strategy == "mtp" && position > 2048 {
    return -1
  }
  let pending = position - self.through
  guard pending > 0 &&
    pending <= self.target_rows &&
    position < history.length() &&
    limit >= 0 &&
    limit <= out.length() else {
    fail("proposal frame mismatch")
  }
  // Depth two writes one provisional KV at position. The next real
  // ingestion starts there, before any query can consume that slot.
  let limit = if self.strategy == "mtp" {
    limit.min(2049 - position)
  } else {
    limit
  }
  let buf = self.host
  // Ingest each full leading stripe before reusing the fixed host frame.
  // The last stripe owns the query. Only real target KV advances through.
  let sharded = self.shard is Some(_)
  let (stripe, n) = ingest_tail(pending)
  for i in 0..<stripe {
    self.fill_ingest(history, 32, 0)
    let queue = self.queues[ingest_queue(i, sharded~)]
    launch_head(queue)
    finish_head(queue)
    self.through += 32
  }
  let ingest = ingest_queue(stripe, sharded~)
  self.fill_ingest(history, n, limit)
  // Both graphs share a stream. Queue the dependent prediction before
  // retiring either event, so ingestion needs no host round trip.
  // Queue 2 contains exactly the ingestion and projection sequence.
  // The control frame selects actual history vs provisional KV. Use one
  // event even for the first prediction, with no extra admission barrier.
  let fused = stripe == 0 && self.send_shard_first && limit > 0
  if fused {
    launch_head(self.queues[2])
  } else {
    launch_head(self.queues[ingest])
    if limit > 0 {
      launch_head(self.queues[1])
    }
  }
  if self.shard is Some(shard) {
    if !fused {
      finish_head(self.queues[ingest])
    }
    self.through = position
    for step in 0..<limit {
      finish_head(self.queues[if fused { 2 } else { 1 + step }])
      let id = self.predict_shard(peer, shard)
      out[step] = id
      if step + 1 < limit {
        buf.unsafe_write_uint32_le(0, 1U)
        buf.unsafe_write_uint32_le(4, position.reinterpret_as_uint())
        buf.unsafe_write_uint32_le(16, id.reinterpret_as_uint())
        buf.unsafe_write_uint32_le(144, 1U)
        self.context.copy_from_fixed_host(
          self.control.unwrap(),
          buf,
          0L,
          0L,
          148L,
        )
        launch_head(self.queues[2])
      }
    }
    return limit
  }
  let deeper = self.strategy == "mtp" && limit > 1
  if deeper {
    launch_head(self.queues[2])
  }
  finish_head(self.queues[ingest])
  self.through = position
  if limit == 0 {
    return 0
  }
  finish_head(self.queues[1])
  if deeper {
    finish_head(self.queues[2])
  }
  self.context.copy_to_fixed_host(
    self.result.unwrap(),
    buf,
    0L,
    0L,
    limit.to_int64() * 4L,
  )
  for i in 0..<limit {
    let p = i * 4
    let id = buf[p].to_int() |
      (buf[p + 1].to_int() << 8) |
      (buf[p + 2].to_int() << 16) |
      (buf[p + 3].to_int() << 24)
    guard id >= 0 && id < 154880 else { fail("nonfinite draft logits") }
    out[i] = id
  }
  limit
}
