///|
/// T11 keeps the original sign and seven mantissa bits. Two fixed exponent
/// bits select 120, 121, {122,119}, or a four-bit delta from the slot base.
/// An entire 128-byte side plane precedes ten 128-byte main-plane beats.
/// This experimental format requires the independent T111 device capability.
pub fn tiered_format(metadata : Byte) -> (Int32, UInt32) raise TransferError {
  if metadata.to_uint() >> 6 != 3U {
    return adaptive_format(metadata)
  }
  let base = 80U + (metadata.to_uint() & 63U)
  if base > 128U {
    raise InvalidChunk
  }
  (11, base)
}

///|
fn tiered_code(exponent : UInt32, base : UInt32) -> (UInt32, UInt32, Int32) {
  match exponent {
    120U => (0U, 0U, 0)
    121U => (1U, 0U, 0)
    122U => (2U, 0U, 1)
    119U => (2U, 1U, 1)
    _ => (3U, exponent - base, 4)
  }
}

///|
fn admit_tiered_group(
  source : BytesView,
  rows : Int32,
  columns : Int32,
) -> Bytes raise TransferError {
  let formats = admit_adaptive_group(source, rows, columns).to_array()
  for segment in 0..<(columns / 64) {
    for block in 0..<(rows / 16) {
      let slot = segment * (rows / 16) + block
      let (width, base) = adaptive_format(formats[slot])
      if width != 12 {
        continue
      }
      let mut extra = 0
      for row in 0..<16 {
        for column in 0..<64 {
          let at = ((block * 16 + row) * columns + segment * 64 + column) * 2
          let word = source[at].to_uint() | (source[at + 1].to_uint() << 8)
          let (_, _, bits) = tiered_code((word >> 7) & 255U, base)
          extra += bits
        }
      }
      if extra <= 1024 {
        formats[slot] = (192U | (base - 80U)).to_byte()
      }
    }
  }
  Bytes::from_array(formats[:])
}

///|
fn tiered_write_bits(
  payload : Array[Byte],
  byte_start : Int32,
  bit : Int32,
  width : Int32,
  value : UInt32,
) -> Unit {
  for i in 0..<width {
    let at = byte_start + (bit + i) / 8
    payload[at] = (payload[at].to_uint() |
    (((value >> i) & 1U) << ((bit + i) % 8))).to_byte()
  }
}

///|
fn pack_tiered_slot(
  source : BytesView,
  columns : Int32,
  block : Int32,
  segment : Int32,
  payload : Array[Byte],
  slot : Int32,
  base : UInt32,
) -> Unit raise TransferError {
  let mut extra = 0
  for row in 0..<16 {
    for column in 0..<64 {
      let at = ((block * 16 + row) * columns + segment * 64 + column) * 2
      let word = source[at].to_uint() | (source[at + 1].to_uint() << 8)
      let exponent = (word >> 7) & 255U
      if exponent < base || exponent >= base + 16U {
        raise InvalidChunk
      }
      let (kind, side, bits) = tiered_code(exponent, base)
      if extra + bits > 1024 {
        raise InvalidChunk
      }
      let code = (word & 127U) | ((word >> 8) & 128U) | (kind << 8)
      tiered_write_bits(payload, slot * 2048, extra, bits, side)
      tiered_write_bits(
        payload,
        slot * 2048 + 128,
        (row * 64 + column) * 10,
        10,
        code,
      )
      extra += bits
    }
  }
}

///|
/// No runtime admission or physical performance is implied by packing alone.
pub fn pack_tiered_group(
  source : BytesView,
  rows : Int32,
  columns : Int32,
) -> AdaptivePackedGroup raise TransferError {
  let metadata = admit_tiered_group(source, rows, columns)
  pack_adaptive_formats(source, rows, columns, metadata[:], tiered=true)
}
