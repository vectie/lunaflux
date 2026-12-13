///|
/// Prepared lossless slots. Metadata is a separate, ordered byte per 2 KiB
/// logical slot; it must never be prepended to each physical payload burst.
pub struct AdaptivePackedGroup {
  priv payload : Bytes
  priv metadata : Bytes
  priv physical_bytes : UInt64
}

///|
pub fn AdaptivePackedGroup::payload(self : Self) -> BytesView {
  self.payload[:]
}

///|
pub fn AdaptivePackedGroup::metadata(self : Self) -> BytesView {
  self.metadata[:]
}

///|
pub fn AdaptivePackedGroup::physical_bytes(self : Self) -> UInt64 {
  self.physical_bytes
}

///|
/// Metadata high bits choose 12/13/14 bits, low bits add to exponent 80.
/// Invalid metadata cannot describe values outside the admitted E14 interval.
pub fn adaptive_format(metadata : Byte) -> (Int32, UInt32) raise TransferError {
  let code = metadata.to_uint()
  let kind = code >> 6
  let base = 80U + (code & 63U)
  if kind > 2U ||
    (kind == 0U && base > 128U) ||
    (kind == 1U && base > 112U) ||
    (kind == 2U && base != 80U) {
    raise InvalidChunk
  }
  (12 + kind.reinterpret_as_int(), base)
}

///|
/// Uses the existing context16/64-column slot order. The format is not yet
/// a physical device capability; callers must not upload it to an E13 image.
pub fn pack_adaptive_group(
  source : BytesView,
  rows : Int32,
  columns : Int32,
) -> AdaptivePackedGroup raise TransferError {
  let metadata = admit_adaptive_group(source, rows, columns)
  pack_adaptive_formats(source, rows, columns, metadata[:])
}

///|
fn admit_adaptive_group(
  source : BytesView,
  rows : Int32,
  columns : Int32,
) -> Bytes raise TransferError {
  paired_shape(rows, columns, source.length())
  let metadata : Array[Byte] = []
  for segment in 0..<(columns / 64) {
    for block in 0..<(rows / 16) {
      let mut lo = 255U
      let mut hi = 0U
      for row in 0..<16 {
        for column in 0..<64 {
          let at = ((block * 16 + row) * columns + segment * 64 + column) * 2
          let word = source[at].to_uint() | (source[at + 1].to_uint() << 8)
          let exponent = (word >> 7) & 255U
          if exponent < 80U || exponent > 143U {
            raise UnrepresentableE14(index=at / 2, word~)
          }
          lo = lo.min(exponent)
          hi = hi.max(exponent)
        }
      }
      let width = if hi - lo < 16U {
        12
      } else if hi - lo < 32U {
        13
      } else {
        14
      }
      let base = lo.min(144U - (1U << (width - 8)))
      let tag = (((width - 12).reinterpret_as_uint() << 6) | (base - 80U)).to_byte()
      metadata.push(tag)
    }
  }
  Bytes::from_array(metadata[:])
}

///|
fn pack_adaptive_formats(
  source : BytesView,
  rows : Int32,
  columns : Int32,
  metadata : BytesView,
  tiered~ : Bool = false,
) -> AdaptivePackedGroup raise TransferError {
  paired_shape(rows, columns, source.length())
  if metadata.length() != source.length() / 2048 {
    raise InvalidChunk
  }
  let payload = Array::make(source.length(), b'\x00')
  let mut physical_bytes = 0UL
  for segment in 0..<(columns / 64) {
    for block in 0..<(rows / 16) {
      let slot = segment * (rows / 16) + block
      let (width, base) = if tiered {
        tiered_format(metadata[slot])
      } else {
        adaptive_format(metadata[slot])
      }
      physical_bytes += (128 * width).to_uint64()
      if width == 11 {
        pack_tiered_slot(source, columns, block, segment, payload, slot, base)
        continue
      }
      let mut dst = slot * 2048
      let mut buffer = 0U
      let mut bits = 0
      for row in 0..<16 {
        for column in 0..<64 {
          let at = ((block * 16 + row) * columns + segment * 64 + column) * 2
          let word = source[at].to_uint() | (source[at + 1].to_uint() << 8)
          let exponent = (word >> 7) & 255U
          if exponent < base || exponent >= base + (1U << (width - 8)) {
            raise InvalidChunk
          }
          let code = (word & 127U) |
            ((word >> 8) & 128U) |
            ((((word >> 7) & 255U) - base) << 8)
          buffer = buffer | (code << bits)
          bits += width
          while bits >= 8 {
            payload[dst] = (buffer & 255U).to_byte()
            dst += 1
            buffer = buffer >> 8
            bits -= 8
          }
        }
      }
    }
  }
  {
    payload: Bytes::from_array(payload[:]),
    metadata: Bytes::from_array(metadata.to_array()[:]),
    physical_bytes,
  }
}
