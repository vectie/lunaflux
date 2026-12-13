///|
/// An exact memory encoding choice, never an arithmetic precision change.
#derive(Eq, Debug)
pub(all) enum PairedEncoding {
  E13
  E14
}

///|
pub struct PairedWeightGroup {
  priv address : UInt64
  priv rows : Int32
  priv columns : Int32
  priv encoding : PairedEncoding
}

///|
/// Prepared once from admitted source groups. No payload access during execution.
pub struct PairedWeightPlan {
  priv groups : Map[UInt64, PairedWeightGroup]
}

///|
fn paired_shape(
  rows : Int32,
  columns : Int32,
  size : Int32,
) -> Unit raise TransferError {
  if ![64, 128, 256, 512, 1024].contains(rows) ||
    ![1024, 2048, 3072].contains(columns) ||
    size != rows * columns * 2 {
    raise InvalidChunk
  }
}

///|
/// Check every word before explicitly selecting E13 or E14 for this row group.
pub fn admit_paired_group(
  source : BytesView,
  rows : Int32,
  columns : Int32,
) -> PairedEncoding raise TransferError {
  paired_shape(rows, columns, source.length())
  let mut paired = true
  for i in 0..<(source.length() / 2) {
    let word = source[2 * i].to_uint() | (source[2 * i + 1].to_uint() << 8)
    let exponent = (word >> 7) & 255U
    if exponent < 80U || exponent > 143U {
      raise UnrepresentableE14(index=i, word~)
    }
    if exponent < 96U || exponent > 127U {
      paired = false
    }
  }
  if paired {
    E13
  } else {
    E14
  }
}

///|
pub fn PairedWeightGroup::new(
  address : UInt64,
  rows : Int32,
  columns : Int32,
  encoding : PairedEncoding,
) -> Self raise TransferError {
  paired_shape(rows, columns, rows * columns * 2)
  let size = rows.to_uint64() * columns.to_uint64() * 2UL
  if address % 2048UL != 0UL ||
    address >= 0x80000000UL ||
    size > 0x80000000UL - address {
    raise InvalidChunk
  }
  { address, rows, columns, encoding, }
}

///|
pub fn PairedWeightPlan::new(
  groups : ArrayView[PairedWeightGroup],
) -> Self raise TransferError {
  if groups.is_empty() {
    raise InvalidChunk
  }
  let sorted = groups.to_owned()
  sorted.sort_by((a, b) => a.address.compare(b.address))
  let map : Map[UInt64, PairedWeightGroup] = Map([])
  let mut end = 0UL
  for group in sorted {
    if group.address < end || map.contains(group.address) {
      raise InvalidChunk
    }
    end = group.address +
      group.rows.to_uint64() * group.columns.to_uint64() * 2UL
    map[group.address] = group
  }
  { groups: map, }
}

///|
pub fn PairedWeightPlan::encoding(
  self : Self,
  address : UInt64,
  rows : Int32,
  columns : Int32,
) -> PairedEncoding raise TransferError {
  guard self.groups.get(address) is Some(g) &&
    g.rows == rows &&
    g.columns == columns else {
    raise InvalidChunk
  }
  g.encoding
}

///|
/// Fixed paired slots: sixteen rows x 64 columns, 1664 payload + 384 zero bytes.
/// A selected encoding is checked again while packing; no silent fallback.
pub fn pack_paired_group(
  source : BytesView,
  rows : Int32,
  columns : Int32,
  encoding : PairedEncoding,
) -> Bytes raise TransferError {
  paired_shape(rows, columns, source.length())
  if encoding == E14 {
    return pack_subtile64_group(source, rows, columns)
  }
  let output = Array::make(source.length(), b'\x00')
  for segment in 0..<(columns / 64) {
    for row_block in 0..<(rows / 16) {
      let mut dst = (segment * (rows / 16) + row_block) * 2048
      let mut buffer = 0U
      let mut bits = 0
      for row in 0..<16 {
        for column in 0..<64 {
          let src = ((row_block * 16 + row) * columns + segment * 64 + column) *
            2
          let word = source[src].to_uint() | (source[src + 1].to_uint() << 8)
          let exponent = (word >> 7) & 255U
          if exponent < 96U || exponent > 127U {
            raise UnrepresentableE14(index=src / 2, word~)
          }
          let code = (word & 127U) |
            ((word >> 8) & 128U) |
            ((exponent - 96U) << 8)
          buffer = buffer | (code << bits)
          bits += 13
          while bits >= 8 {
            output[dst] = (buffer & 255U).to_byte()
            dst += 1
            buffer = buffer >> 8
            bits -= 8
          }
        }
      }
    }
  }
  Bytes::from_array(output[:])
}

///|
fn paired_matrix_instructions(
  device : @device.DeviceContract,
  dst : Int32,
  input : Int32,
  address : UInt64,
  rows : Int32,
  columns : Int32,
  plan : PairedWeightPlan,
) -> Array[@device.Instruction] raise @device.AdapterError {
  let ops : Array[@device.Instruction] = []
  let mut row = 0
  while row < rows {
    let base = address + row.to_uint64() * columns.to_uint64() * 2UL
    guard plan.groups.get(base) is Some(g) &&
      g.columns == columns &&
      g.rows <= rows - row else {
      raise @device.InvalidInstruction
    }
    // A 2048-row descriptor retains the existing 1024-row packing geometry.
    // Keep the prefetcher alive across two adjacent E13 groups. Smaller
    // groups cannot be merged this way: the descriptor's low row bits would
    // select a different physical layout. Stay within the replayed N=2048.
    let next_base = base + g.rows.to_uint64() * columns.to_uint64() * 2UL
    let merged = g.rows == 1024 &&
      g.encoding == E13 &&
      rows - row >= 2048 &&
      (match plan.groups.get(next_base) {
        Some(next) =>
          next.rows == 1024 && next.columns == columns && next.encoding == E13
        None => false
      })
    let count = if merged { 2048 } else { g.rows }
    ops.push(
      @device.Instruction::bf16_gemv(
        device,
        dst + row,
        input,
        base,
        count,
        columns,
        lossless_e14=true,
        context16=true,
        contiguous_weights=true,
        subtile_weights=true,
        paired_e13=g.encoding == E13,
      ),
    )
    row += count
  }
  ops
}

///|
// Transform typed instructions before chunking; never patch serialized programs.
fn paired_program_ops(
  device : @device.DeviceContract,
  ops : ArrayView[@device.Instruction],
  plan : PairedWeightPlan,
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
    for
      next in paired_matrix_instructions(
        device,
        w[1].reinterpret_as_int(),
        w[2].reinterpret_as_int(),
        w[8].to_uint64(),
        w[4].reinterpret_as_int(),
        w[5].reinterpret_as_int(),
        plan,
      ) {
      result.push(next)
    }
  }
  result
}

///|
pub fn PairedWeightPlan::to_json(self : Self) -> Json {
  let addresses = self.groups.keys().to_array()
  addresses.sort()
  Json(
    addresses.map(a => {
      let g = self.groups[a]
      (
        {
          "address": g.address,
          "rows": g.rows,
          "columns": g.columns,
          "encoding": if g.encoding == E13 {
            "E13"
          } else {
            "E14"
          },
          "logical_bytes": g.rows.to_uint64() * g.columns.to_uint64() * 2UL,
          "physical_bytes": g.rows.to_uint64() *
          g.columns.to_uint64() *
          (if g.encoding == E13 { 13UL } else { 14UL }) /
          8UL,
        } : Json)
    }),
  )
}

///|
pub fn PairedWeightPlan::physical_bytes(self : Self) -> UInt64 {
  let mut bytes = 0UL
  for _, g in self.groups {
    bytes += g.rows.to_uint64() *
      g.columns.to_uint64() *
      (if g.encoding == E13 { 13UL } else { 14UL }) /
      8UL
  }
  bytes
}
