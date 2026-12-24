///|
/// Borrowed weights for a complete recurrent branch. They outlive the prepared
/// queue; only the program's request caches and intermediate frames are owned.
pub(all) struct RecurrentBlockWeights {
  query : @device.Allocation
  key : @device.Allocation
  value : @device.Allocation
  forget_low : @device.Allocation
  forget_expansion : @device.Allocation
  beta : @device.Allocation
  dt_bias : @device.Allocation
  a_log : @device.Allocation
  gate_low : @device.Allocation
  gate_expansion : @device.Allocation
  norm : @device.Allocation
  output : @device.Allocation
  query_conv : @device.Allocation
  key_conv : @device.Allocation
  value_conv : @device.Allocation
}

///|
pub fn RecurrentDeltaProgram::with_block(
  block : @block.RecurrentBlockCudaSource,
) -> Self raise @precision.PrecisionPlanError {
  let base = RecurrentDeltaProgram::with_convolution(
    block.delta(),
    block.convolution(),
  )
  let extra = block.plan().frame_bytes()
  guard extra <= 9223372036854775807L - base.workspace_bytes() else {
    raise MemoryBudgetExceeded
  }
  let fused = block.fused_step_symbol() is Some(_)
  let saved_conv_frames = if fused {
    3L * block.convolution().plan().frame_bytes()
  } else {
    0L
  }
  {
    source: block.delta(),
    convolution: Some(block.convolution()),
    block: Some(block),
    maximum_rows: base.maximum_rows,
    cache_bytes: base.cache_bytes,
    owned_bytes: base.owned_bytes - saved_conv_frames + extra,
    launch_count: (if block.input_region_tiles() is Some(_) {
      if fused {
        7
      } else {
        10
      }
    } else if fused {
      12
    } else {
      15
    }) +
    (if fused { 1 } else { block.delta().stage_count() }) +
    (if block.plan().publication() == ReduceFloat32BeforeRound { 1 } else { 0 }),
    status: Fresh,
    cache: None,
    histories: [],
    functions: [],
    intermediates: [],
    launches: [],
    queue: None,
    tensor_boundary: None,
  }
}

///|
/// Prepare the whole hidden→recurrent→hidden branch once, including all
/// projections and controls. There are no CPU handoffs between its 16 launches.
pub fn RecurrentDeltaProgram::prepare_block(
  self : Self,
  context : @device.Context,
  aot : @device.Module,
  stream : @device.Stream,
  weights : RecurrentBlockWeights,
  maximum_state_bytes~ : Int64,
  maximum_workspace_bytes~ : Int64,
  counts~ : @device.Allocation,
  sequence_offsets~ : @device.Allocation,
  sequence_slots~ : @device.Allocation,
  reset_flags~ : @device.Allocation,
  hidden~ : @device.Allocation,
  output~ : @device.Allocation,
  prefix~ : ArrayView[@device.OrderedKernelLaunch] = [],
  suffix~ : ArrayView[@device.OrderedKernelLaunch] = [],
) -> Unit raise @device.DeviceError {
  guard self.block is Some(_) else {
    raise InvalidArgument(OrderedExecutorCreate)
  }
  self.prepare(
    context,
    aot,
    stream,
    maximum_state_bytes~,
    maximum_workspace_bytes~,
    counts~,
    sequence_offsets~,
    sequence_slots~,
    reset_flags~,
    output~,
    query=hidden,
    key=hidden,
    value=hidden,
    log_decay=hidden,
    beta=hidden,
    hidden~,
    block_weights=weights,
    convolution_weights=FixedArray::from_array([
      weights.query_conv,
      weights.key_conv,
      weights.value_conv,
    ]),
    prefix~,
    suffix~,
  )
}

///|
fn allocate_block_frame(
  owner : RecurrentDeltaProgram,
  context : @device.Context,
  source : @block.RecurrentBlockCudaSource,
) -> FixedArray[@device.Allocation] raise @device.DeviceError {
  let plan = source.plan()
  let (rows, _, _) = plan.delta().capacity()
  let (heads, _, _) = plan.delta().geometry()
  let (_, rank) = plan.projection_geometry()
  let full = plan.convolution().frame_bytes()
  let low = rows.to_int64() * rank.to_int64() * 2L
  let beta = rows.to_int64() * heads.to_int64() * 2L
  let sizes = [
    full,
    full,
    full,
    low,
    full,
    beta,
    beta,
    full * 2L,
    low,
    full,
    full,
    full,
  ]
  if plan.publication() == ReduceFloat32BeforeRound {
    let (hidden, _) = plan.projection_geometry()
    sizes.push(rows.to_int64() * hidden.to_int64() * 4L)
  }
  FixedArray::from_array(
    sizes.map(size => {
      let allocation = context.allocate(size)
      owner.intermediates.push(allocation)
      allocation
    }),
  )
}

///|
fn append_block_launch(
  owner : RecurrentDeltaProgram,
  aot : @device.Module,
  source : @block.RecurrentBlockCudaSource,
  launches : Array[@device.OrderedKernelLaunch],
  stage : Int32,
  grid_x : Int32,
  grid_y : Int32,
  block_x : Int32,
  arguments : Array[@device.KernelArgument],
) -> Unit raise @device.DeviceError {
  let function = aot.load_function(@utf8.encode(source.symbol(stage)))
  owner.functions.push(function)
  launches.push(
    @device.OrderedKernelLaunch::new(
      function,
      @device.KernelLaunchDimensions::new(
        grid_x~,
        grid_y~,
        grid_z=1,
        block_x~,
        block_y=1,
        block_z=1,
        shared_memory_bytes=0,
      ),
      @device.KernelArguments::new(arguments),
    ),
  )
}

///|
fn append_block_projection(
  owner : RecurrentDeltaProgram,
  aot : @device.Module,
  source : @block.RecurrentBlockCudaSource,
  launches : Array[@device.OrderedKernelLaunch],
  stage : Int32,
  counts : @device.Allocation,
  input : @device.Allocation,
  weight : @device.Allocation,
  output : @device.Allocation,
  input_width : Int32,
  output_width : Int32,
) -> Unit raise @device.DeviceError {
  let (rows, _, _) = source.plan().delta().capacity()
  let out_cells = rows.to_int64() * output_width.to_int64()
  let out_element = if stage == 15 &&
    source.plan().publication() == ReduceFloat32BeforeRound {
    4L
  } else {
    2L
  }
  let (grid, threads) = source.projection_launch(input_width, output_width) catch {
    _ => raise InvalidArgument(AotKernelLaunch)
  }
  append_block_launch(owner, aot, source, launches, stage, grid, 1, threads, [
    region(counts, 20L, 4L),
    region(input, rows.to_int64() * input_width.to_int64() * 2L, 2L),
    region(weight, output_width.to_int64() * input_width.to_int64() * 2L, 2L),
    region(output, out_cells * out_element, out_element),
  ])
}

///|
fn append_block_prefix(
  owner : RecurrentDeltaProgram,
  aot : @device.Module,
  source : @block.RecurrentBlockCudaSource,
  launches : Array[@device.OrderedKernelLaunch],
  counts : @device.Allocation,
  hidden : @device.Allocation,
  weights : RecurrentBlockWeights,
  frame : FixedArray[@device.Allocation],
) -> Unit raise @device.DeviceError {
  let plan = source.plan()
  let (hidden_width, rank) = plan.projection_geometry()
  let (heads, _, _) = plan.delta().geometry()
  let (channels, _) = plan.convolution().geometry()
  let (rows, _, _) = plan.delta().capacity()
  if source.input_region_tiles() is Some(tiles) {
    let arguments = [
      region(counts, 20L, 4L),
      region(hidden, rows.to_int64() * hidden_width.to_int64() * 2L, 2L),
    ]
    for
      (weight, index, width) in [
        (weights.query, 0, channels),
        (weights.key, 1, channels),
        (weights.value, 2, channels),
        (weights.forget_low, 3, rank),
        (weights.beta, 5, heads),
        (weights.gate_low, 8, rank),
      ] {
      arguments.push(
        region(weight, width.to_int64() * hidden_width.to_int64() * 2L, 2L),
      )
      arguments.push(
        region(frame[index], rows.to_int64() * width.to_int64() * 2L, 2L),
      )
    }
    append_block_launch(
      owner, aot, source, launches, 17, tiles, 1, 128, arguments,
    )
  }
  for index, weight in [weights.query, weights.key, weights.value] {
    if source.input_region_tiles() is Some(_) {
      continue
    }
    append_block_projection(
      owner,
      aot,
      source,
      launches,
      index,
      counts,
      hidden,
      weight,
      frame[index],
      hidden_width,
      channels,
    )
  }
  if source.input_region_tiles() is None {
    append_block_projection(
      owner,
      aot,
      source,
      launches,
      3,
      counts,
      hidden,
      weights.forget_low,
      frame[3],
      hidden_width,
      rank,
    )
  }
  append_block_projection(
    owner,
    aot,
    source,
    launches,
    4,
    counts,
    frame[3],
    weights.forget_expansion,
    frame[4],
    rank,
    channels,
  )
  if source.input_region_tiles() is None {
    append_block_projection(
      owner,
      aot,
      source,
      launches,
      5,
      counts,
      hidden,
      weights.beta,
      frame[5],
      hidden_width,
      heads,
    )
  }
  let beta_bytes = rows.to_int64() * heads.to_int64() * 2L
  append_block_launch(
    owner,
    aot,
    source,
    launches,
    6,
    ((beta_bytes / 2L + 255L) / 256L).to_int(),
    1,
    256,
    [
      region(counts, 20L, 4L),
      region(frame[5], beta_bytes, 2L),
      region(frame[6], beta_bytes, 2L),
    ],
  )
  let full = plan.convolution().frame_bytes()
  append_block_launch(
    owner,
    aot,
    source,
    launches,
    7,
    ((full / 2L + 255L) / 256L).to_int(),
    1,
    256,
    [
      region(counts, 20L, 4L),
      region(frame[4], full, 2L),
      region(weights.dt_bias, channels.to_int64() * 4L, 4L),
      region(weights.a_log, heads.to_int64() * 4L, 4L),
      region(frame[7], full * 2L, 4L),
    ],
  )
  if source.input_region_tiles() is None {
    append_block_projection(
      owner,
      aot,
      source,
      launches,
      8,
      counts,
      hidden,
      weights.gate_low,
      frame[8],
      hidden_width,
      rank,
    )
  }
  append_block_projection(
    owner,
    aot,
    source,
    launches,
    9,
    counts,
    frame[8],
    weights.gate_expansion,
    frame[9],
    rank,
    channels,
  )
}

///|
fn append_block_suffix(
  owner : RecurrentDeltaProgram,
  aot : @device.Module,
  source : @block.RecurrentBlockCudaSource,
  launches : Array[@device.OrderedKernelLaunch],
  counts : @device.Allocation,
  weights : RecurrentBlockWeights,
  frame : FixedArray[@device.Allocation],
  output : @device.Allocation,
) -> Unit raise @device.DeviceError {
  let plan = source.plan()
  let (hidden, _) = plan.projection_geometry()
  let (heads, dimension, _) = plan.delta().geometry()
  let (channels, _) = plan.convolution().geometry()
  let (rows, _, _) = plan.delta().capacity()
  let full = plan.convolution().frame_bytes()
  append_block_launch(owner, aot, source, launches, 14, rows, heads, 128, [
    region(counts, 20L, 4L),
    region(frame[10], full, 2L),
    region(frame[9], full, 2L),
    region(weights.norm, dimension.to_int64() * 2L, 2L),
    region(frame[11], full, 2L),
  ])
  append_block_projection(
    owner,
    aot,
    source,
    launches,
    15,
    counts,
    frame[11],
    weights.output,
    if plan.publication() == ReduceFloat32BeforeRound {
      frame[12]
    } else {
      output
    },
    channels,
    hidden,
  )
  if plan.publication() == ReduceBFloat16AfterRound {
    owner.tensor_boundary = Some((launches.length(), output, hidden))
  } else if plan.publication() == ReduceFloat32BeforeRound {
    owner.tensor_boundary = Some((launches.length(), frame[12], hidden))
    let cells = rows.to_int64() * hidden.to_int64()
    append_block_launch(
      owner,
      aot,
      source,
      launches,
      16,
      ((cells + 255L) / 256L).to_int(),
      1,
      256,
      [
        region(counts, 20L, 4L),
        region(frame[12], cells * 4L, 4L),
        region(output, cells * 2L, 2L),
      ],
    )
  }
}
