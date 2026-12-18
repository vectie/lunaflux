///|
pub fn IndexedSparseDecoderFrame::metadata_bytes(self : Self) -> Int64 {
  self.history.metadata_bytes()
}

///|
pub fn IndexedSparseDecoderFrame::append_metadata(
  self : Self,
  state : Array[@device.Allocation],
) -> Unit raise @device.DeviceError {
  self.history.append_metadata(state)
}

///|
/// Complete sparse attention sublayer. The caller owns the single executor;
/// all weights, input/output, reset/counts and pool APE remain borrowed.
pub struct IndexedSparseDecoderFrame {
  priv source : @source.IndexedSparseDecoderCudaSource
  priv projection : IndexedSparseProjectionFrame
  priv history : @sparse.IndexedSparseHistory
  priv attention : @sparse.IndexedSparseAttentionFrame
  priv envelope : @hyper.HyperConnectionFrame
  priv buffers : Array[@device.Allocation]
  priv functions : Array[@device.Function]
  priv launches : Array[@device.OrderedKernelLaunch]
  priv mut state : State
  priv mut tensor_boundary : (Int32, @device.Allocation, Int32)?
}

///|
pub fn IndexedSparseDecoderFrame::new(
  source : @source.IndexedSparseDecoderCudaSource,
) -> Self {
  {
    source,
    projection: IndexedSparseProjectionFrame::new(source.projection()),
    history: @sparse.IndexedSparseHistory::new(source.history()),
    attention: @sparse.IndexedSparseAttentionFrame::new(source.attention()),
    envelope: @hyper.HyperConnectionFrame::new(source.envelope()),
    buffers: [],
    functions: [],
    launches: [],
    state: Fresh,
    tensor_boundary: None,
  }
}

///|
pub fn IndexedSparseDecoderFrame::source_bytes(self : Self) -> Bytes {
  self.source.source_bytes()
}

///|
/// Borrowed envelope for startup-only composition of adjacent HC effects.
pub fn IndexedSparseDecoderFrame::hyper_envelope(
  self : Self,
) -> @hyper.HyperConnectionFrame {
  self.envelope
}

///|
pub fn IndexedSparseDecoderFrame::workspace_bytes(self : Self) -> Int64 {
  self.source.plan().workspace_bytes() +
  self.source.attention().scratch_bytes() +
  self.envelope.workspace_bytes() -
  self.source.envelope().plan().workspace_bytes()
}

///|
pub fn IndexedSparseDecoderFrame::state_bytes(self : Self) -> Int64 {
  self.history.state_bytes()
}

///|
/// Transient index/attention storage, dead after the ordered sublayer returns.
/// Persistent history, pooled keys and selected indices are not included.
pub fn IndexedSparseDecoderFrame::transient_scratch_bytes(self : Self) -> Int64 {
  self.source.attention().scratch_bytes()
}

///|
pub fn IndexedSparseDecoderFrame::prepare(
  self : Self,
  context : @device.Context,
  aot : @device.Module,
  maximum_workspace_bytes~ : Int64,
  maximum_state_bytes~ : Int64,
  counts~ : @device.Allocation,
  reset_flag~ : @device.Allocation,
  hidden~ : @device.Allocation,
  output~ : @device.Allocation,
  projection_weights~ : ArrayView[@device.Allocation],
  pool_ape~ : @device.Allocation,
  output_weight~ : @device.Allocation,
  hyper_weights~ : ArrayView[@device.Allocation],
  input_positions? : @device.Allocation,
  page_ports? : @sparse.SparseHistoryPagePorts,
  transient_scratch? : @device.Allocation,
) -> Unit raise {
  guard self.state is Fresh &&
    projection_weights.length() == 12 &&
    hyper_weights.length() == 4 &&
    self.workspace_bytes() <= maximum_workspace_bytes &&
    self.state_bytes() <= maximum_state_bytes else {
    raise @device.DeviceError::InvalidArgument(OrderedExecutorCreate)
  }
  self.state = Failed
  let plan = self.source.plan()
  let attention_output = context.allocate(plan.attention_output_bytes())
  self.buffers.push(attention_output)
  let execution_attention = plan.projection().execution_attention()
  let (execution_heads, _, _, execution_values) = execution_attention.attention_geometry()
  let execution_bytes = execution_attention.capacity().0.to_int64() *
    execution_heads.to_int64() *
    execution_values.to_int64() *
    2L
  let latent_output = if plan.projection().cache_law() is LatentBFloat16 {
    let buffer = context.allocate(execution_bytes)
    self.buffers.push(buffer)
    buffer
  } else {
    attention_output
  }
  self.envelope.prepare(
    context,
    aot,
    counts~,
    input=hidden,
    output~,
    function_weight=hyper_weights[0],
    base=hyper_weights[1],
    scale=hyper_weights[2],
    norm_weight=hyper_weights[3],
    maximum_workspace_bytes=self.envelope.workspace_bytes(),
  )
  self.projection.prepare_projected(
    context,
    input_positions?,
    aot,
    maximum_workspace_bytes=self.projection.workspace_bytes(),
    query_counts=counts,
    hidden=self.envelope.branch_input(),
    weights=projection_weights,
  )
  let sparse = self.projection.prepare_retained_attention(
    context,
    aot,
    self.history,
    self.attention,
    maximum_state_bytes~,
    maximum_attention_workspace_bytes=self.attention.workspace_bytes(),
    reset_flag~,
    pool_ape~,
    output=latent_output,
    input_positions?,
    page_ports?,
    transient_scratch?,
  )
  self.launches.append(self.envelope.prefix())
  self.launches.append(sparse)
  if self.source.expansion() is Some((name, (grid, block))) {
    let function = aot.load_function(@utf8.encode(name))
    self.functions.push(function)
    self.launches.push(
      @device.OrderedKernelLaunch::new(
        function,
        @device.KernelLaunchDimensions::new(
          grid_x=grid,
          grid_y=1,
          grid_z=1,
          block_x=block,
          block_y=1,
          block_z=1,
          shared_memory_bytes=0,
        ),
        @device.KernelArguments::new([
          @device.KernelArgument::device_region(
            counts,
            offset=0L,
            byte_count=20L,
            alignment=4L,
          ),
          region(latent_output, execution_bytes),
          region(projection_weights[5], plan.projection().weight_bytes()[5]),
          region(attention_output, plan.attention_output_bytes()),
        ]),
      ),
    )
  }
  let function = aot.load_function(@utf8.encode(self.source.output_symbol()))
  self.functions.push(function)
  let (hidden_width, _, _) = plan.projection().geometry()
  let (rows, _) = plan.projection().attention().capacity()
  let out_bytes = rows.to_int64() * hidden_width.to_int64() * 2L
  let partial = plan.publication() == ReduceFloat32BeforeRound
  let projection_output = if partial {
    let buffer = context.allocate(out_bytes * 2L)
    self.buffers.push(buffer)
    buffer
  } else {
    self.envelope.branch_output()
  }
  let (output_grid, output_block) = self.source.output_launch()
  self.launches.push(
    @device.OrderedKernelLaunch::new(
      function,
      @device.KernelLaunchDimensions::new(
        grid_x=output_grid,
        grid_y=1,
        grid_z=1,
        block_x=output_block,
        block_y=1,
        block_z=1,
        shared_memory_bytes=0,
      ),
      @device.KernelArguments::new([
        @device.KernelArgument::device_region(
          counts,
          offset=0L,
          byte_count=20L,
          alignment=4L,
        ),
        region(attention_output, plan.attention_output_bytes()).requiring_alignment(
          self.source.output_operand_alignment(),
        ),
        region(output_weight, plan.output_weight_bytes()).requiring_alignment(
          self.source.output_operand_alignment(),
        ),
        region(
          projection_output,
          if partial {
            out_bytes * 2L
          } else {
            out_bytes
          },
        ),
      ]),
    ),
  )
  if plan.publication() == ReduceBFloat16AfterRound {
    self.tensor_boundary = Some(
      (self.launches.length(), projection_output, hidden_width),
    )
  }
  if partial {
    self.tensor_boundary = Some(
      (self.launches.length(), projection_output, hidden_width),
    )
    let publish = aot.load_function(
      @utf8.encode(self.source.output_symbol() + "_publish"),
    )
    self.functions.push(publish)
    self.launches.push(
      @device.OrderedKernelLaunch::new(
        publish,
        @device.KernelLaunchDimensions::new(
          grid_x=((out_bytes / 2L + 255L) / 256L).to_int(),
          grid_y=1,
          grid_z=1,
          block_x=256,
          block_y=1,
          block_z=1,
          shared_memory_bytes=0,
        ),
        @device.KernelArguments::new([
          @device.KernelArgument::device_region(
            counts,
            offset=0L,
            byte_count=20L,
            alignment=4L,
          ),
          region(projection_output, out_bytes * 2L),
          region(self.envelope.branch_output(), out_bytes),
        ]),
      ),
    )
  }
  self.launches.append(self.envelope.suffix())
  self.state = Prepared
}

///|
pub fn IndexedSparseDecoderFrame::tensor_width(self : Self) -> Int32? {
  if self.source.plan().publication() != LocalBFloat16 {
    let (hidden, _, _) = self.source.plan().projection().geometry()
    Some(hidden)
  } else {
    None
  }
}

///|
pub fn IndexedSparseDecoderFrame::tensor_is_bfloat16(self : Self) -> Bool {
  self.source.plan().publication() == ReduceBFloat16AfterRound
}

///|
pub fn IndexedSparseDecoderFrame::tensor_boundary(
  self : Self,
) -> (Int32, @device.Allocation, Int32)? raise @device.DeviceError {
  guard self.state is Prepared else {
    raise InvalidArgument(OrderedExecutorCreate)
  }
  self.tensor_boundary
}

///|
pub fn IndexedSparseDecoderFrame::launches(
  self : Self,
) -> ArrayView[@device.OrderedKernelLaunch] raise @device.DeviceError {
  guard self.state is Prepared else {
    raise InvalidArgument(OrderedExecutorCreate)
  }
  self.launches[:]
}

///|
/// Borrowed device-side overflow descriptor. Output delivery must honor errors
/// before publishing a frame; this does not force a diagnostic host readback.
pub fn IndexedSparseDecoderFrame::append_descriptor(
  self : Self,
) -> @device.Allocation raise @device.DeviceError {
  self.history.append_descriptor()
}

///|
/// Close the borrowing executor first, including on partial preparation failure.
pub fn IndexedSparseDecoderFrame::close(
  self : Self,
) -> Unit raise @device.DeviceError {
  if self.state is Closed {
    return
  }
  self.state = Failed
  self.launches.clear()
  while self.functions.last() is Some(function) {
    function.close()
    ignore(self.functions.pop())
  }
  self.attention.close()
  self.history.close()
  self.projection.close()
  self.envelope.close()
  while self.buffers.last() is Some(buffer) {
    buffer.close()
    ignore(self.buffers.pop())
  }
  self.state = Closed
}
