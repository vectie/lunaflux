///|
pub(all) suberror DecodeError {
  InvalidPosition
  InvalidLayout
  Device(@device.AdapterError)
}

///|
/// Diagnostic single-sequence step. Programs must execute in order with retained
/// scratch and exclusive device ownership. KV positions 0..<position must already
/// be committed for this sequence. Preparation is outside the execution loop.
pub struct DecodeStep {
  priv position : Int32
  priv programs : ReadOnlyArray[@device.PreparedProgram]
  priv embedding : UInt64
  priv indirect_bf16 : Bool
  priv fused_swiglu : Bool
  priv lossless_e14 : Bool
  priv context16 : Bool
  priv contiguous_weights : Bool
  priv subtile_weights : Bool
  priv paired_weights : PairedWeightPlan?
  priv adaptive_weights : AdaptiveWeightPlan?
  priv constants : UInt64
  priv logits : UInt64
}

///|
pub fn DecodeStep::position(self : Self) -> Int32 {
  self.position
}

///|
pub fn DecodeStep::program_count(self : Self) -> Int32 {
  self.programs.length()
}

///|
pub fn DecodeStep::program(
  self : Self,
  index : Int32,
) -> @device.PreparedProgram? {
  self.programs.get(index)
}

///|
pub fn DecodeStep::embedding_address(self : Self) -> UInt64 {
  self.embedding
}

///|
pub fn DecodeStep::uses_indirect_bf16(self : Self) -> Bool {
  self.indirect_bf16
}

///|
pub fn DecodeStep::uses_fused_swiglu(self : Self) -> Bool {
  self.fused_swiglu
}

///|
pub fn DecodeStep::uses_lossless_e14(self : Self) -> Bool {
  self.lossless_e14
}

///|
pub fn DecodeStep::uses_context16(self : Self) -> Bool {
  self.context16
}

///|
/// Whether cold weights use the versioned contiguous 256-column stripe layout.
pub fn DecodeStep::uses_contiguous_weights(self : Self) -> Bool {
  self.contiguous_weights
}

///|
/// E144 readiness units: 64 columns, with unchanged 256-column retirement.
pub fn DecodeStep::uses_subtile_weights(self : Self) -> Bool {
  self.subtile_weights
}

///|
pub fn DecodeStep::paired_weight_plan(self : Self) -> PairedWeightPlan? {
  self.paired_weights
}

///|
pub fn DecodeStep::adaptive_weight_plan(self : Self) -> AdaptiveWeightPlan? {
  self.adaptive_weights
}

///|
pub fn DecodeStep::constants_address(self : Self) -> UInt64 {
  self.constants
}

///|
pub fn DecodeStep::logits_address(self : Self) -> UInt64 {
  self.logits
}

///|
/// FP32 cos[64], sin[64], -sin[64], then 128 positive zero words.
/// Qwen3 default RoPE: theta=1e6, head_dim=128, rotate_half convention.
pub fn DecodeStep::constants(self : Self) -> Bytes {
  let words : Array[Float] = []
  for kind in 0..<3 {
    for i in 0..<64 {
      let angle = self.position.to_double() /
        @math.pow(1000000.0, i.to_double() / 64.0)
      let value = if kind == 0 { @math.cos(angle) } else { @math.sin(angle) }
      words.push(Float::from_double(if kind == 2 { -value } else { value }))
    }
  }
  for _ in 0..<128 {
    words.push(0.0)
  }
  let bytes = Array::make(words.length() * 4, b'\x00')
  for i, word in words {
    for k in 0..<4 {
      bytes[i * 4 + k] = (word.reinterpret_as_uint() >> (k * 8)).to_byte()
    }
  }
  Bytes::from_array(bytes[:])
}

///|
fn required_norm(
  layout : @layout.Layout,
  ordinal : Int32,
) -> UInt64 raise DecodeError {
  guard layout.expanded_norm(ordinal) is Some(region) else {
    raise InvalidLayout
  }
  region.address
}

///|
fn required_weight(
  layout : @layout.Layout,
  ordinal : Int32,
) -> UInt64 raise DecodeError {
  guard layout.weight(ordinal) is Some(region) else { raise InvalidLayout }
  region.address
}

///|
/// All 28 decoder layers, final RMSNorm and all 151936 tied output rows.
/// BF16 weights remain in DDR; activations and KV are FP32. This uses the
/// published approximate-unary numerical contract, not BF16 activation rounding.
pub fn prepare_decode_step(
  device : @device.DeviceContract,
  layout : @layout.Layout,
  position : Int32,
  resident~ : Bool = false,
  indirect_bf16~ : Bool = false,
  fused_swiglu~ : Bool = false,
  lossless_e14~ : Bool = false,
  context16~ : Bool = false,
  contiguous_weights~ : Bool = false,
  subtile_weights~ : Bool = false,
  paired_weights~ : PairedWeightPlan? = None,
  adaptive_weights~ : AdaptiveWeightPlan? = None,
  descriptor_prefetch~ : Bool = false,
  second_embedding~ : Bool = false,
  third_embedding~ : Bool = false,
  logits_overlap~ : Bool = false,
) -> DecodeStep raise DecodeError {
  if logits_overlap &&
    !(resident &&
    adaptive_weights is Some(w) &&
    w.uses_dual_vector_layout() &&
    w.uses_stream512()) {
    raise InvalidLayout
  }
  if (second_embedding && third_embedding) ||
    ((second_embedding || third_embedding) && !resident) {
    raise InvalidLayout
  }
  if descriptor_prefetch && (adaptive_weights is None || !resident) {
    raise InvalidLayout
  }
  if adaptive_weights is Some(_) &&
    (!subtile_weights || paired_weights is Some(_)) {
    raise InvalidLayout
  }
  if adaptive_weights is Some(_) &&
    layout.reserve().address + layout.reserve().bytes > 0x7ff00000UL {
    raise InvalidLayout
  }
  if paired_weights is Some(_) && !subtile_weights {
    raise InvalidLayout
  }
  if subtile_weights && !contiguous_weights {
    raise InvalidLayout
  }
  if contiguous_weights && !context16 {
    raise InvalidLayout
  }
  if context16 && !lossless_e14 {
    raise InvalidLayout
  }
  if lossless_e14 && indirect_bf16 {
    raise InvalidLayout
  }
  if position < 0 || position >= layout.context() {
    raise InvalidPosition
  }
  let base = layout.workspace().address +
    (if third_embedding {
      8192UL
    } else if second_embedding {
      4096UL
    } else {
      0UL
    })
  if layout.workspace().bytes < 615936UL {
    raise InvalidLayout
  }
  let programs : Array[@device.PreparedProgram] = []
  let reserve = layout.reserve()
  let positions = layout.context().to_uint64()
  if resident && 1048576UL + positions * (607744UL + 1280UL) > reserve.bytes {
    raise InvalidLayout
  }
  // Keep per-position numerical evidence intact until the trial's timer stops.
  // The first MiB of reserve belongs to board qualification.
  let logits = if resident {
    reserve.address + 1048576UL + position.to_uint64() * 607744UL
  } else {
    base + 8192UL
  }
  let constants = if resident {
    reserve.address +
    1048576UL +
    positions * 607744UL +
    position.to_uint64() * 1280UL
  } else {
    base + 4096UL
  }
  for layer in 0..<28 {
    programs.push(
      prepare_decoder_layer(
        device,
        layout,
        layer,
        position,
        base,
        constants,
        indirect_bf16~,
        fused_swiglu~,
        lossless_e14~,
        context16~,
        contiguous_weights~,
        subtile_weights~,
        paired_weights~,
        adaptive_weights~,
      ),
    )
  }
  let operations : Array[@device.Instruction] = []
  let head = required_weight(layout, 0)
  let gamma = required_norm(layout, 309)
  try {
    operations.push(@device.Instruction::load(device, 10240, gamma, 1024))
    norm(operations, 1024, 0, 10240, 1024)
    let mut row = 0
    while row < 151936 {
      let rows = (151936 - row).min(4096)
      // Only the final projection can borrow scratch above the final gamma.
      // The last 384 outputs retain a disjoint range even though STORE drains.
      let scratch = if logits_overlap && row / 4096 % 2 == 1 {
        20480
      } else {
        16384
      }
      operations.push(
        @device.Instruction::bf16_gemv(
          device,
          scratch,
          1024,
          head + row.to_uint64() * 2048UL,
          rows,
          1024,
          lossless_e14~,
          context16~,
          contiguous_weights~,
          subtile_weights~,
        ),
      )
      operations.push(
        @device.Instruction::store(
          device,
          scratch,
          logits + row.to_uint64() * 4UL,
          rows,
        ),
      )
      row += rows
    }
    let operations = if adaptive_weights is Some(plan) {
      adaptive_program_ops(device, operations[:], plan)
    } else if paired_weights is Some(plan) {
      paired_program_ops(device, operations[:], plan)
    } else {
      operations
    }
    programs.push(@device.PreparedProgram::new(operations[:]))
  } catch {
    e => raise Device(e)
  }
  {
    position,
    programs: if resident {
      let program = @device.PreparedProgram::concatenate(programs[:]) catch {
        e => raise Device(e)
      }
      ReadOnlyArray::from_array([
        if descriptor_prefetch {
          program.with_descriptor_prefetch()
        } else {
          program
        },
      ])
    } else {
      ReadOnlyArray::from_array(programs)
    },
    embedding: base,
    indirect_bf16,
    fused_swiglu,
    lossless_e14,
    context16,
    contiguous_weights,
    subtile_weights,
    paired_weights,
    adaptive_weights,
    constants,
    logits,
  }
}
