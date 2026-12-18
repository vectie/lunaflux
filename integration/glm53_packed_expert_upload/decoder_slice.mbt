///|
/// A contiguous checkpoint-backed decoder slice, suitable for one device or a
/// pipeline stage. Input/output are four-stream BF16 residual frames. This is
/// not an embedding, vocabulary head, sampler or distributed transport owner.
pub struct GlmDecoderSlice {
  priv retain_first : Bool
  priv checkpoint_rows : Int32
  priv first_layer : Int32
  priv end_layer : Int32
  priv model_layer_count : Int32
  priv maximum_rows : Int32
  priv residual_bytes : Int64
  priv buffer_count : Int32
  priv layers : Array[GlmDecoderLayer]
  priv mut read_ahead : @device.Function?
  priv buffers : Array[@device.Allocation]
  priv scratch_plan : @parallel.SerialScratch
  priv scratch_buffers : Array[@device.Allocation]
  priv expert_scratch_plan : @parallel.SerialScratch
  priv expert_scratch_buffers : Array[@device.Allocation]
  priv descriptors : Array[@device.Allocation]
  priv mut queue : @device.OrderedKernelExecutor?
  priv tensor_group : (Int32, Int32)?
  priv mut collective_queue : @collective_program.CollectiveKernelProgram?
  priv mut collective_count : Int32
  priv submitted_by_width : FixedArray[UInt64]
  priv mut plan_sequence : UInt64
  priv mut global_sequence : UInt64
  priv mut launch_count : Int32
  priv mut status : RecurrentLayerState
}

///|
/// Select the official hybrid layer schedule once. Per-layer ceilings constrain
/// pure plans; preparation additionally checks the aggregate device ceiling.
/// Sparse history currently represents one contiguous request, so a slice with
/// DSA layers cannot be prepared as multi-request attention.
pub fn GlmDecoderSlice::new(
  spec : @glm53_spec.Glm53FlashSpec,
  first_layer~ : Int32,
  end_layer~ : Int32,
  maximum_rows~ : Int32,
  maximum_sequences~ : Int32,
  cache_slots~ : Int32,
  maximum_history~ : Int32,
  index_layer_norm_epsilon~ : Double,
  maximum_layer_state_bytes~ : Int64,
  maximum_layer_workspace_bytes~ : Int64,
  maximum_layer_expert_bytes~ : Int64,
  accuracy~ : @precision_ir.Accuracy,
  hc_reduction~ : @precision_ir.HyperControlReduction = Ordered,
  recurrent_evaluation~ : @precision_ir.RecurrentEvaluationLaw = OrderedTokenFloat32,
  matrix_law~ : @precision_ir.DenseDotLaw = ScalarFloat32,
  matrix_staging~ : @matrix.MatrixStaging = Synchronous,
  matrix_tile_rows~ : Int32 = 16,
  matrix_reuse_minimum_inner~ : Int32 = 0,
  retain_first~ : Bool = false,
  checkpoint_rows~ : Int32 = 2,
  sparse_matrix_staging~ : @matrix.MatrixStaging = Synchronous,
  sparse_matrix_row_reuse? : @matrix.MatrixRowReuse,
  sparse_accumulation~ : @precision_ir.AttentionAccumulationLaw = OrderedFloat32,
  index_scoring~ : @precision_ir.IndexScoringLaw = OrderedBFloat16,
  sparse_cache~ : @precision_ir.SparseCacheLaw = ExpandedBFloat16,
  expert_scaled_dot_law~ : @precision_ir.ScaledDotReductionLaw = DecodeOperandsFloat32,
  expert_transport~ : @matrix.ExpertTransport = IndexedRows,
  expert_fragment_slots~ : Int32 = 1,
  expert_scale_partitions~ : Int32 = 1,
  moe_reduction~ : @precision_ir.MoeReductionPlacement = ExpertPartialsFloat32,
  tensor_publication~ : @precision_ir.ProjectionPublication = ReduceFloat32BeforeRound,
  shared_matrix_columns~ : Int32 = 64,
  tensor_group? : (Int32, Int32),
  paged_history? : @history_domain.PagedHistoryDomain,
) -> Self raise {
  guard first_layer >= 0 &&
    end_layer > first_layer &&
    end_layer <= spec.layer_count() &&
    maximum_rows > 0 else {
    raise @precision_ir.PrecisionPlanError::IllegalPlacement
  }
  let layers : Array[GlmDecoderLayer] = []
  if paged_history is Some(domain) {
    let (_, _, context, sequences) = domain.geometry()
    guard context == maximum_history && sequences == maximum_sequences else {
      raise @precision_ir.PrecisionPlanError::IllegalPlacement
    }
  }
  let single = paged_history is Some(d) && d.serial_pool_tail()
  guard !retain_first ||
    (
      single &&
      recurrent_evaluation is OrderedTokenFloat32 &&
      maximum_rows >= checkpoint_rows &&
      (checkpoint_rows == 2 || checkpoint_rows == 3)
    ) else {
    raise @precision_ir.PrecisionPlanError::IllegalPlacement
  }
  let recurrent_slots = if retain_first {
    checkpoint_rows
  } else if single {
    1
  } else {
    cache_slots
  }
  for layer_index in first_layer..<end_layer {
    let layer : GlmDecoderLayer = match spec.attention_kind(layer_index) {
      KimiDeltaAttention =>
        match spec.feed_forward_kind(layer_index) {
          DenseSwiGlu =>
            Recurrent(
              GlmRecurrentLayer::with_dense_block(
                spec,
                hc_reduction~,
                layer_index~,
                maximum_rows~,
                maximum_sequences=if single { 1 } else { maximum_sequences },
                cache_slots=recurrent_slots,
                maximum_state_bytes=maximum_layer_state_bytes,
                evaluation=recurrent_evaluation,
                matrix_law~,
                matrix_staging~,
                matrix_tile_rows~,
                matrix_reuse_minimum_inner~,
                retain_first~,
                tensor_publication~,
                tensor_group?,
              ),
            )
          RoutedMixtureOfExperts =>
            Recurrent(
              GlmRecurrentLayer::with_moe_block(
                spec,
                hc_reduction~,
                layer_index~,
                maximum_rows~,
                maximum_sequences=if single { 1 } else { maximum_sequences },
                cache_slots=recurrent_slots,
                maximum_state_bytes=maximum_layer_state_bytes,
                maximum_expert_bytes=maximum_layer_expert_bytes,
                accuracy~,
                evaluation=recurrent_evaluation,
                matrix_law~,
                matrix_staging~,
                matrix_tile_rows~,
                matrix_reuse_minimum_inner~,
                retain_first~,
                expert_scaled_dot_law~,
                expert_transport~,
                shared_matrix_columns~,
                expert_fragment_slots~,
                expert_scale_partitions~,
                moe_reduction~,
                tensor_publication~,
                tensor_group?,
              ),
            )
        }
      DeepSeekSparseAttention => {
        guard paged_history is Some(_) ||
          (maximum_sequences == 1 && cache_slots == 1) else {
          raise @precision_ir.PrecisionPlanError::IllegalPlacement
        }
        Sparse(
          GlmSparseLayer::new(
            spec,
            hc_reduction~,
            layer_index~,
            maximum_queries=maximum_rows,
            maximum_history~,
            paged_history?,
            index_layer_norm_epsilon~,
            maximum_state_bytes=maximum_layer_state_bytes,
            maximum_workspace_bytes=maximum_layer_workspace_bytes,
            maximum_expert_bytes=maximum_layer_expert_bytes,
            accuracy~,
            matrix_law~,
            matrix_staging=sparse_matrix_staging,
            matrix_row_reuse?=sparse_matrix_row_reuse,
            attention_accumulation=sparse_accumulation,
            index_scoring~,
            sparse_cache~,
            expert_scaled_dot_law~,
            expert_transport~,
            shared_matrix_columns~,
            expert_fragment_slots~,
            expert_scale_partitions~,
            moe_reduction~,
            tensor_publication~,
            tensor_group?,
          ),
        )
      }
    }
    guard layer.workspace_bytes() <= maximum_layer_workspace_bytes &&
      layer.state_bytes() <= maximum_layer_state_bytes else {
      raise @precision_ir.PrecisionPlanError::MemoryBudgetExceeded
    }
    layers.push(layer)
  }
  let count = end_layer - first_layer
  {
    first_layer,
    end_layer,
    retain_first,
    checkpoint_rows,
    model_layer_count: spec.layer_count(),
    maximum_rows,
    residual_bytes: maximum_rows.to_int64() *
    spec.hidden_size().to_int64() *
    spec.hyper_connection_streams().to_int64() *
    2L,
    buffer_count: (count - 1).min(2),
    layers,
    buffers: [],
    scratch_plan: @parallel.SerialScratch::new(
      layers.map(layer => layer.transient_scratch_bytes())[:],
    ),
    scratch_buffers: [],
    expert_scratch_plan: @parallel.SerialScratch::new(
      layers.map(layer => layer.expert_scratch_bytes())[:],
    ),
    expert_scratch_buffers: [],
    descriptors: [],
    queue: None,
    tensor_group,
    collective_queue: None,
    read_ahead: None,
    collective_count: 0,
    submitted_by_width: FixedArray::make(maximum_rows, 0UL),
    plan_sequence: 0UL,
    global_sequence: 1UL,
    launch_count: 0,
    status: Fresh,
  }
}

///|
pub fn GlmDecoderSlice::layer_range(self : Self) -> (Int32, Int32) {
  (self.first_layer, self.end_layer)
}

///|
pub fn GlmDecoderSlice::source_bytes(self : Self) -> Bytes {
  self.layers.fold(init=b"", (source, layer) => {
    source + b"\n" + layer.source_bytes()
  })
}

///|
/// Persistent state is included, as are at most two reusable residual buffers.
pub fn GlmDecoderSlice::workspace_bytes(self : Self) -> Int64 {
  self.layers.fold(init=self.residual_bytes * self.buffer_count.to_int64(), (
    bytes,
    layer,
  ) => bytes + layer.workspace_bytes()) -
  self.scratch_plan.saved_bytes() -
  self.expert_scratch_plan.saved_bytes()
}

///|
pub fn GlmDecoderSlice::required_device_bytes(
  self : Self,
  checkpoint : @precision_materialize.PackedCheckpoint,
) -> Int64 raise {
  let mut bytes = self.residual_bytes * self.buffer_count.to_int64()
  for layer in self.layers {
    bytes += layer.required_device_bytes(checkpoint)
  }
  bytes -
  self.scratch_plan.saved_bytes() -
  self.expert_scratch_plan.saved_bytes()
}

///|
pub fn GlmDecoderSlice::device_bytes(self : Self) -> Int64 {
  self.layers.fold(
    init=self.residual_bytes * self.buffers.length().to_int64(),
    (bytes, layer) => bytes + layer.device_bytes(),
  ) -
  (if self.scratch_buffers.is_empty() {
    0L
  } else {
    self.scratch_plan.saved_bytes()
  }) -
  (if self.expert_scratch_buffers.is_empty() {
    0L
  } else {
    self.expert_scratch_plan.saved_bytes()
  })
}

///|
pub fn GlmDecoderSlice::launch_count(self : Self) -> Int32 {
  self.launch_count
}

///|
/// Bind all layer budgets before acquiring device memory. The two scratch
/// frames alternate; each layer consumes its predecessor's physical output.
pub fn GlmDecoderSlice::prepare(
  self : Self,
  context : @device.Context,
  aot : @device.Module,
  stream : @device.Stream,
  checkpoint : @precision_materialize.PackedCheckpoint,
  root : @approved_fs.ApprovedRoot,
  maximum_device_bytes~ : Int64,
  chunk_bytes~ : Int32,
  limits~ : @streaming_safetensors.StreamingSafetensorsLimits,
  counts~ : @device.Allocation,
  sequence_offsets~ : @device.Allocation,
  sequence_slots~ : @device.Allocation,
  reset_flags~ : @device.Allocation,
  sparse_reset_flag~ : @device.Allocation,
  hidden~ : @device.Allocation,
  output~ : @device.Allocation,
  prefix_launches~ : ArrayView[@device.OrderedKernelLaunch] = [],
  suffix_launches~ : ArrayView[@device.OrderedKernelLaunch] = [],
  vocabulary_boundary? : (
    Int32,
    @device.Allocation,
    @device.Allocation,
    Int32,
    Int32,
  ),
  collective? : @device.TensorCollectiveOwner,
  generation~ : UInt64 = 1UL,
  retirement~ : @parallel.RetirementPolicy = EachCollective,
  replay~ : @parallel.ReplayPolicy = Eager,
  replay_budget_bytes~ : Int64 = 0L,
  overlap_experts~ : Bool = false,
  read_ahead_bytes? : Int32,
  tap? : (Int32, @device.Allocation, @device.Allocation) -> @device.OrderedKernelLaunch? raise,
  fuse_hyper~ : Bool = false,
  fuse_controls~ : Bool = false,
  defer_hyper~ : Bool = false,
  input_positions? : @device.Allocation,
  page_ports? : @history_frame.SparseHistoryPagePorts,
) -> Unit raise {
  guard self.status is Fresh else {
    raise @device.DeviceError::InvalidArgument(OrderedExecutorCreate)
  }
  guard (self.tensor_group is Some(_)) == (collective is Some(_)) else {
    raise @device.DeviceError::InvalidArgument(OrderedExecutorCreate)
  }
  if self.tensor_group is Some((rank, world_size)) && collective is Some(owner) {
    owner.validate_group(rank~, world_size~)
  }
  let budgets = self.layers.map(layer => layer.required_device_bytes(checkpoint))
  let total = budgets.fold(
    init=self.residual_bytes * self.buffer_count.to_int64(),
    (bytes, layer_bytes) => bytes + layer_bytes,
  )
  guard total -
    self.scratch_plan.saved_bytes() -
    self.expert_scratch_plan.saved_bytes() <=
    maximum_device_bytes else {
    raise @precision_ir.PrecisionPlanError::MemoryBudgetExceeded
  }
  self.status = Failed
  for _ in 0..<self.buffer_count {
    self.buffers.push(context.allocate(self.residual_bytes))
  }
  // The one ordered decoder queue retires each sparse sublayer before the
  // next. Expert forks never access this scratch and join within their layer.
  // No persistent pooled key, page metadata or selected index is aliased.
  if self.scratch_plan.bytes() > 0L {
    self.scratch_buffers.push(context.allocate(self.scratch_plan.bytes()))
  }
  // A routed producer may overlap its shared producer, never another layer.
  // Give only routed activation/transport a separate serial arena. All forks,
  // down consumers and TP publications retire before the next layer writes it.
  if self.expert_scratch_plan.bytes() > 0L {
    self.expert_scratch_buffers.push(
      context.allocate(self.expert_scratch_plan.bytes()),
    )
  }
  let mut launches = prefix_launches.to_owned()
  let mut boundaries : Array[@collective_program.ReductionBoundary] = []
  if read_ahead_bytes is Some(n) {
    guard collective is Some(_) &&
      n >= 0 &&
      n % 16 == 0 &&
      replay
      is (CaptureDecodeCollectives
      | CaptureRangeCollectives(_)
      | CaptureExactCollectives(_)
      | CaptureWindowedCollectives(_, _)) else {
      raise @device.DeviceError::InvalidArgument(OrderedExecutorCreate)
    }
    self.read_ahead = Some(aot.load_function(@block.read_ahead_symbol(n)))
  }
  let mut forks = []
  let hyper_sites = []
  let tapped_after = []
  for index, layer in self.layers {
    let input = if index == 0 { hidden } else { self.buffers[(index - 1) % 2] }
    let next = if index == self.layers.length() - 1 {
      output
    } else {
      self.buffers[index % 2]
    }
    layer.prepare(
      context,
      aot,
      checkpoint,
      root,
      maximum_device_bytes=budgets[index],
      chunk_bytes~,
      limits~,
      counts~,
      sequence_offsets~,
      sequence_slots~,
      reset_flags~,
      sparse_reset_flag~,
      input_positions?,
      page_ports?,
      transient_scratch?=self.scratch_buffers.get(0),
      expert_scratch?=self.expert_scratch_buffers.get(0),
      hidden=input,
      output=next,
    )
    // The final reduction of the preceding layer is already bound. Only
    // borrow the next layer's immutable Q weights after its upload succeeds.
    if index > 0 &&
      self.read_ahead is Some(function) &&
      read_ahead_bytes is Some(n) &&
      layer is Recurrent(recurrent) {
      let q = recurrent.weights.allocation(0)
      let site = boundaries.length() - 1
      guard site >= 0 && q.byte_count() >= n.to_int64().max(16L) else {
        raise @device.DeviceError::InvalidArgument(OrderedExecutorCreate)
      }
      let argument = @device.KernelArgument::device_region(
        q,
        offset=0L,
        byte_count=n.to_int64().max(16L),
        alignment=16L,
      )
      let dims = @device.KernelLaunchDimensions::new(
        grid_x=64,
        grid_y=1,
        grid_z=1,
        block_x=128,
        block_y=1,
        block_z=1,
        shared_memory_bytes=0,
      )
      boundaries[site] = boundaries[site].with_read_ahead(
        @device.OrderedKernelLaunch::new(
          function,
          dims,
          @device.KernelArguments::new([argument]),
        ),
      )
    }
    for (sublayer, before_kernel, partials, width) in layer.tensor_boundaries() {
      boundaries.push(
        @collective_program.ReductionBoundary::new(
          before_kernel=launches.length() + before_kernel,
          width~,
          operation_id=(self.first_layer + index) * 3 + sublayer,
          buffer=partials,
          bfloat16=layer.tensor_kind(sublayer) == Bf16SumAllReduce,
        ),
      )
    }
    if overlap_experts && layer.producer_fork() is Some(span) {
      forks.push(
        span.shift(launches.length()) catch {
          _ => raise @device.DeviceError::InvalidArgument(OrderedExecutorCreate)
        },
      )
    }
    if fuse_hyper || fuse_controls || defer_hyper {
      for (first, last, frame) in layer.hyper_sites() {
        hyper_sites.push(
          (launches.length() + first, launches.length() + last, frame),
        )
      }
    }
    launches.append(layer.launches())
    if tap is Some(bind) &&
      bind(self.first_layer + index, next, counts) is Some(sample) {
      tapped_after.push(launches.length() - 1)
      launches.push(sample)
    }
    if layer is Sparse(sparse) {
      self.descriptors.push(sparse.append_descriptor())
    }
  }
  if vocabulary_boundary is Some((cut, send, receive, width, world)) {
    boundaries.push(
      @collective_program.ReductionBoundary::fixed_gather(
        before_kernel=launches.length() + cut,
        local_width=width,
        world~,
        operation_id=self.end_layer * 3,
        send~,
        receive~,
      ),
    )
  }
  launches.append(suffix_launches)
  if fuse_hyper || fuse_controls || defer_hyper {
    let (fused, rewrite) = fuse_hyper_sites(
      launches,
      hyper_sites,
      aot,
      post_square=fuse_hyper,
      control_tail=fuse_controls,
      deferred=defer_hyper,
      tapped_after~,
    )
    boundaries = boundaries.map(boundary => boundary.remap(rewrite))
    forks = forks.map(span => rewrite.fork(span))
    launches = fused
  }
  match collective {
    None =>
      self.queue = Some(
        context.create_ordered_kernel_executor(stream, launches),
      )
    Some(owner) => {
      self.collective_queue = Some(
        @collective_program.CollectiveKernelProgram::new(
          context,
          stream,
          launches,
          boundaries,
          owner~,
          generation~,
          maximum_rows=self.maximum_rows,
          retirement~,
          replay~,
          replay_budget_bytes~,
          forks~,
        ),
      )
      self.collective_count = boundaries.length()
    }
  }
  self.launch_count = launches.length()
  self.status = Ready
}

///|
/// Overflow ports, in sparse layer order, for model-level output delivery.
pub fn GlmDecoderSlice::append_descriptors(
  self : Self,
) -> ArrayView[@device.Allocation] {
  self.descriptors[:]
}
