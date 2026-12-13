///|
pub struct AdaptiveWeightGroup {
  priv address : UInt64
  priv rows : Int32
  priv columns : Int32
  priv metadata : Bytes
}

///|
pub struct AdaptiveWeightPlan {
  priv groups : Map[UInt64, AdaptiveWeightGroup]
  priv metadata : Bytes
  priv physical_bytes : UInt64
  priv dual_vector : Bool
  priv stream512 : Bool
}

///|
pub fn AdaptiveWeightGroup::new(
  address : UInt64,
  rows : Int32,
  columns : Int32,
  source : BytesView,
) -> Self raise TransferError {
  paired_shape(rows, columns, source.length())
  if address % 2048UL != 0UL ||
    address >= 0x7ff00000UL ||
    source.length().to_uint64() > 0x7ff00000UL - address {
    raise InvalidChunk
  }
  {
    address,
    rows,
    columns,
    metadata: admit_adaptive_group(source, rows, columns),
  }
}

///|
pub fn AdaptiveWeightPlan::new(
  groups : ArrayView[AdaptiveWeightGroup],
  dual_vector~ : Bool = false,
  stream512~ : Bool = false,
) -> Self raise TransferError {
  if groups.is_empty() || (stream512 && !dual_vector) {
    raise InvalidChunk
  }
  let sorted = groups.to_owned()
  sorted.sort_by((a, b) => a.address.compare(b.address))
  let map : Map[UInt64, AdaptiveWeightGroup] = Map([])
  let metadata = Array::make(1048576, b'\xff')
  let mut end = 0UL
  let mut physical_bytes = 0UL
  for g in sorted {
    if g.address < end ||
      map.contains(g.address) ||
      (dual_vector && g.rows > 512) {
      raise InvalidChunk
    }
    end = g.address + g.rows.to_uint64() * g.columns.to_uint64() * 2UL
    map[g.address] = g
    for i, tag in g.metadata {
      let (width, _) = adaptive_format(tag)
      metadata[(g.address / 2048UL).to_uint().reinterpret_as_int() + i] = tag
      physical_bytes += (width * 128).to_uint64()
    }
  }
  {
    groups: map,
    metadata: Bytes::from_array(metadata[:]),
    physical_bytes,
    dual_vector,
    stream512,
  }
}

///|
pub fn AdaptiveWeightPlan::uses_dual_vector_layout(self : Self) -> Bool {
  self.dual_vector
}

///|
/// S512 is request geometry, not a different weight encoding or row layout.
pub fn AdaptiveWeightPlan::uses_stream512(self : Self) -> Bool {
  self.stream512
}

///|
pub fn AdaptiveWeightPlan::group_rows(
  self : Self,
  rows : Int32,
) -> Int32 raise TransferError {
  if self.dual_vector {
    dual_vector_group_rows(rows)
  } else {
    context16_group_rows(rows)
  }
}

///|
pub fn AdaptiveWeightPlan::layout_identity(self : Self) -> String {
  if self.dual_vector {
    DUAL_VECTOR_WEIGHT_LAYOUT
  } else {
    "adaptive-12-13-14-context16-k256-subtile64/v1"
  }
}

///|
/// The fixed, reserved plane is uploaded once with the encoded weights.
pub fn AdaptiveWeightPlan::metadata(self : Self) -> BytesView {
  self.metadata[:]
}

///|
pub fn AdaptiveWeightPlan::physical_bytes(self : Self) -> UInt64 {
  self.physical_bytes
}

///|
/// Aligned metadata transactions, including repeated overfetch at short groups.
/// 1024-row groups use 256 slots. S512 admits 128-slot streams for full
/// 512-row groups; smaller groups retain the original 16-slot requests.
pub fn AdaptiveWeightPlan::metadata_read_bytes(self : Self) -> UInt64 {
  let mut bytes = 0UL
  for (_, g) in self.groups {
    let slots = if g.rows == 1024 {
      256
    } else if self.stream512 && g.rows == 512 {
      128
    } else {
      16
    }
    let mut at = 0
    while at < g.metadata.length() {
      let offset = ((g.address / 2048UL + at.to_uint64()) % 128UL)
        .to_uint()
        .reinterpret_as_int()
      bytes += ((offset + slots + 127) / 128 * 128).to_uint64()
      at += slots
    }
  }
  bytes
}

///|
pub fn AdaptiveWeightPlan::pack(
  self : Self,
  address : UInt64,
  rows : Int32,
  columns : Int32,
  source : BytesView,
) -> Bytes raise TransferError {
  guard self.groups.get(address) is Some(g) &&
    g.rows == rows &&
    g.columns == columns else {
    raise InvalidChunk
  }
  pack_adaptive_formats(source, rows, columns, g.metadata[:]).payload
}

///|
pub fn AdaptiveWeightPlan::to_json(self : Self) -> Json {
  let addresses = self.groups.keys().to_array()
  addresses.sort()
  Json(
    addresses.map(address => {
      let g = self.groups[address]
      let counts = Array::make(3, 0)
      for tag in g.metadata {
        counts[tag.to_int() >> 6] += 1
      }
      (
        {
          "address": address,
          "rows": g.rows,
          "columns": g.columns,
          "tile_counts_12_13_14": ToJson::to_json(counts),
          "logical_bytes": g.rows.to_uint64() * g.columns.to_uint64() * 2UL,
        } : Json)
    }),
  )
}

///|
// Keep the qualified 2048-row maximum, preserve every original descriptor
// boundary, and never merge smaller groups with a different packing geometry.
fn adaptive_program_ops(
  device : @device.DeviceContract,
  ops : ArrayView[@device.Instruction],
  plan : AdaptiveWeightPlan,
) -> Array[@device.Instruction] raise @device.AdapterError {
  let result : Array[@device.Instruction] = []
  for op in ops {
    let w = op.words()
    if w[0] != 4U {
      result.push(op)
      continue
    }
    if w[10] != 6U {
      raise @device.InvalidInstruction
    }
    let rows = w[4].reinterpret_as_int()
    let columns = w[5].reinterpret_as_int()
    let mut row = 0
    while row < rows {
      let base = w[8].to_uint64() + row.to_uint64() * columns.to_uint64() * 2UL
      guard plan.groups.get(base) is Some(g) &&
        g.columns == columns &&
        g.rows <= rows - row else {
        raise @device.InvalidInstruction
      }
      let next_base = base + g.rows.to_uint64() * columns.to_uint64() * 2UL
      let merged = g.rows == 1024 &&
        rows - row >= 2048 &&
        (match plan.groups.get(next_base) {
          Some(next) => next.rows == 1024 && next.columns == columns
          None => false
        })
      let count = if merged { 2048 } else { g.rows }
      result.push(
        @device.Instruction::bf16_gemv(
          device,
          w[1].reinterpret_as_int() + row,
          w[2].reinterpret_as_int(),
          base,
          count,
          columns,
          lossless_e14=true,
          context16=true,
          contiguous_weights=true,
          subtile_weights=true,
          adaptive_weights=true,
        ),
      )
      row += count
    }
  }
  result
}
