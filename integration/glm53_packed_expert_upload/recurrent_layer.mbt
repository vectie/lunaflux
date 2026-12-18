///|
priv enum RecurrentLayerState {
  Fresh
  Prepared
  Ready
  Active
  Failed
  Closed
}

///|
/// Executable checkpoint-backed KDA branch, optionally with the complete
/// residual-stream attention envelope and early-layer dense FFN. Owns weights, request state and
/// intermediates, borrowing the module, stream and frame I/O.
pub struct GlmRecurrentLayer {
  priv spec : @glm53_spec.Glm53FlashSpec
  priv layer_index : Int32
  priv output_pack : (Bytes, Int32, Int32)?
  priv program : @recurrent.RecurrentDeltaProgram
  priv weights : @upload.CheckpointDeviceWeights
  priv hyper : @hyper.HyperConnectionFrame?
  priv ffn : GlmFfn?
  priv tensor_group : (Int32, Int32)?
  priv mut status : RecurrentLayerState
}

///|
pub fn GlmRecurrentLayer::new(
  spec : @glm53_spec.Glm53FlashSpec,
  layer_index~ : Int32,
  maximum_rows~ : Int32,
  maximum_sequences~ : Int32,
  cache_slots~ : Int32,
  maximum_state_bytes~ : Int64,
  evaluation~ : @precision_ir.RecurrentEvaluationLaw = OrderedTokenFloat32,
  matrix_law~ : @precision_ir.DenseDotLaw = ScalarFloat32,
  matrix_staging~ : @matrix.MatrixStaging = Synchronous,
  matrix_tile_rows~ : Int32 = 16,
  matrix_reuse_minimum_inner~ : Int32 = 0,
  retain_first~ : Bool = false,
  tensor_publication~ : @precision_ir.ProjectionPublication = ReduceFloat32BeforeRound,
  tensor_group? : (Int32, Int32),
) -> Self raise {
  let plan = recurrent_block_plan(
    spec,
    layer_index~,
    maximum_rows~,
    maximum_sequences~,
    cache_slots~,
    maximum_state_bytes~,
    evaluation~,
    matrix_law~,
    tensor_publication~,
    tensor_group?,
  )
  let (channels, _) = plan.convolution().geometry()
  let hidden_width = spec.hidden_size()
  let packed_output = retain_first &&
    cache_slots == 3 &&
    tensor_group is Some(_) &&
    matrix_law == ShapeAwareFloat32 &&
    plan.publication() == ReduceFloat32BeforeRound &&
    channels <= 4096 &&
    channels % 32 == 0 &&
    hidden_width % 8 == 0
  let source = @block.recurrent_block_source(
    plan,
    symbol_prefix=(if retain_first && cache_slots == 3 {
        "glm_triple_recurrent_"
      } else if retain_first {
        "glm_pair_recurrent_"
      } else {
        "glm_recurrent_"
      }) +
      layer_index.to_string(),
    packed_output~,
    fuse_input_projections=matrix_law == ShapeAwareFloat32,
    matrix_staging~,
    matrix_tile_rows~,
    matrix_reuse_minimum_inner~,
    retain_first~,
  )
  {
    spec,
    layer_index,
    output_pack: if packed_output {
      Some((@utf8.encode(source.symbol(15) + "_pack"), hidden_width, channels))
    } else {
      None
    },
    program: @recurrent.RecurrentDeltaProgram::with_block(source),
    weights: @upload.CheckpointDeviceWeights::new(),
    hyper: None,
    ffn: None,
    tensor_group,
    status: Fresh,
  }
}

///|
pub fn GlmRecurrentLayer::source_bytes(self : Self) -> Bytes {
  let attention = match self.hyper {
    None => self.program.source_bytes()
    Some(hyper) => hyper.source_bytes() + b"\n" + self.program.source_bytes()
  }
  match self.ffn {
    None => attention
    Some(ffn) => attention + b"\n" + ffn.source_bytes()
  }
}

///|
pub fn GlmRecurrentLayer::workspace_bytes(self : Self) -> Int64 {
  let extra = match self.hyper {
    None => 0L
    Some(hyper) => hyper.workspace_bytes()
  }
  let ffn_bytes = match self.ffn {
    None => 0L
    Some(ffn) => ffn.workspace_bytes()
  }
  self.program.workspace_bytes() + extra + ffn_bytes
}

///|
pub fn GlmRecurrentLayer::device_bytes(self : Self) -> Int64 {
  let banks = match self.ffn {
    None => 0L
    Some(ffn) => ffn.owned_bank_bytes()
  }
  self.workspace_bytes() + self.weights.device_bytes() + banks
}

///|
/// Bind once and transfer directly into owned device weights. The total budget
/// includes request state/intermediates, not just checkpoint weight bytes.
pub fn GlmRecurrentLayer::prepare(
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
  hidden~ : @device.Allocation,
  output~ : @device.Allocation,
) -> Unit raise {
  self.prepare_layer(
    context,
    aot,
    Some(stream),
    checkpoint,
    root,
    maximum_device_bytes~,
    chunk_bytes~,
    limits~,
    counts~,
    sequence_offsets~,
    sequence_slots~,
    reset_flags~,
    hidden~,
    output~,
  )
}

///|
fn GlmRecurrentLayer::prepare_layer(
  self : Self,
  context : @device.Context,
  aot : @device.Module,
  stream : @device.Stream?,
  checkpoint : @precision_materialize.PackedCheckpoint,
  root : @approved_fs.ApprovedRoot,
  maximum_device_bytes~ : Int64,
  chunk_bytes~ : Int32,
  limits~ : @streaming_safetensors.StreamingSafetensorsLimits,
  counts~ : @device.Allocation,
  sequence_offsets~ : @device.Allocation,
  sequence_slots~ : @device.Allocation,
  reset_flags~ : @device.Allocation,
  hidden~ : @device.Allocation,
  output~ : @device.Allocation,
  expert_scratch? : @device.Allocation,
) -> Unit raise {
  let banks = match self.ffn {
    None => 0L
    Some(ffn) => ffn.bank_bytes()
  }
  guard stream is None || !(self.ffn is Some(ffn) && ffn.is_tensor_parallel()) else {
    raise @device.DeviceError::InvalidArgument(OrderedExecutorCreate)
  }
  guard self.status is Fresh &&
    maximum_device_bytes >= self.workspace_bytes() &&
    banks <= maximum_device_bytes - self.workspace_bytes() else {
    raise @device.DeviceError::InvalidArgument(OrderedExecutorCreate)
  }
  self.status = Failed
  errdefer {
    self.status = Failed
  }
  let bound = self.bound_weights(checkpoint)
  self.weights.upload(
    context,
    checkpoint,
    root,
    bound,
    maximum_device_bytes=maximum_device_bytes - self.workspace_bytes() - banks,
    chunk_bytes~,
    limits~,
  )
  // The uploaded output matrix belongs exclusively to this layer. Repack
  // before binding any borrowed regions and never during graph replay.
  if self.output_pack is Some((name, columns, inner)) {
    let weight = self.weights.allocation(11)
    let args = @device.KernelArguments::new([
      @device.KernelArgument::device_region(
        weight,
        offset=0L,
        byte_count=columns.to_int64() * inner.to_int64() * 2L,
        alignment=16L,
      ),
    ])
    let dims = @device.KernelLaunchDimensions::new(
      grid_x=columns / 4,
      grid_y=1,
      grid_z=1,
      block_x=256,
      block_y=1,
      block_z=1,
      shared_memory_bytes=0,
    )
    let startup = context.create_stream()
    defer startup.close()
    let pack = aot.load_function(name)
    defer pack.close()
    pack.launch_synchronous(dims, args, startup)
  }
  let attention_output = match self.ffn {
    None => output
    Some(ffn) => {
      ffn.prepare(
        context,
        aot,
        self.weights,
        checkpoint,
        root,
        layer_index=self.layer_index,
        chunk_bytes~,
        limits~,
        counts~,
        output~,
        transient_scratch?=expert_scratch,
      )
      ffn.input()
    }
  }
  let (input, branch_output, prefix, attention_suffix) : (
    @device.Allocation,
    @device.Allocation,
    ArrayView[@device.OrderedKernelLaunch],
    ArrayView[@device.OrderedKernelLaunch],
  ) = match self.hyper {
    None => (hidden, attention_output, [], [])
    Some(hyper) => {
      hyper.prepare(
        context,
        aot,
        counts~,
        input=hidden,
        output=attention_output,
        function_weight=self.weights.allocation(15),
        base=self.weights.allocation(16),
        scale=self.weights.allocation(17),
        norm_weight=self.weights.allocation(18),
        maximum_workspace_bytes=hyper.workspace_bytes(),
      )
      (
        hyper.branch_input(),
        hyper.branch_output(),
        hyper.prefix(),
        hyper.suffix(),
      )
    }
  }
  let suffix = attention_suffix.to_owned()
  if self.ffn is Some(ffn) {
    for launch in ffn.launches {
      suffix.push(launch)
    }
  }
  let weights = recurrent_device_weights(self.weights)
  match stream {
    Some(stream) => {
      self.program.prepare_block(
        context,
        aot,
        stream,
        weights,
        maximum_state_bytes=self.program.state_bytes(),
        maximum_workspace_bytes=self.program.workspace_bytes(),
        counts~,
        sequence_offsets~,
        sequence_slots~,
        reset_flags~,
        hidden=input,
        output=branch_output,
        prefix~,
        suffix~,
      )
      self.status = Ready
    }
    None => {
      self.program.prepare_block_frame(
        context,
        aot,
        weights,
        maximum_state_bytes=self.program.state_bytes(),
        maximum_workspace_bytes=self.program.workspace_bytes(),
        counts~,
        sequence_offsets~,
        sequence_slots~,
        reset_flags~,
        hidden=input,
        output=branch_output,
        prefix~,
        suffix~,
      )
      self.status = Prepared
    }
  }
}

///|
pub fn GlmRecurrentLayer::submit(
  self : Self,
  live_rows~ : Int32,
) -> Unit raise @device.DeviceError {
  guard self.status is Ready else { raise Busy(OrderedExecutorEnqueue) }
  errdefer {
    self.status = Failed
  }
  self.program.submit(live_rows~)
  self.status = Active
}

///|
pub fn GlmRecurrentLayer::poll(self : Self) -> Bool raise @device.DeviceError {
  guard self.status is Active else {
    raise InvalidArgument(OrderedExecutorPoll)
  }
  errdefer {
    self.status = Failed
  }
  if self.program.poll() {
    self.status = Ready
    true
  } else {
    false
  }
}

///|
/// Close/abort the queue before releasing its borrowed weights. Failed startup
/// retains explicit cleanup authority, including partially transferred weights.
pub fn GlmRecurrentLayer::close(self : Self) -> Unit raise @device.DeviceError {
  match self.status {
    Closed => return
    Fresh | Prepared | Ready | Active | Failed => ()
  }
  self.status = Failed
  self.program.abort()
  if self.ffn is Some(ffn) {
    ffn.close()
  }
  if self.hyper is Some(hyper) {
    hyper.close()
  }
  self.weights.close()
  self.status = Closed
}
