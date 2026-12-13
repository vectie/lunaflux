///|
/// Row group for an E142 descriptor, whose row count is a multiple of 64
/// and at most 4096. Descriptors and packing use identical group boundaries.
pub fn context16_group_rows(rows : Int32) -> Int32 raise TransferError {
  if rows <= 0 || rows > 4096 || rows % 64 != 0 {
    raise InvalidChunk
  }
  let mut group = 1024
  while rows % group != 0 {
    group /= 2
  }
  group
}

///|
/// Losslessly pack one E142 row group. A physical 1 KiB slot holds two
/// adjacent logical rows x 256 columns. Splitting K in halves retains the
/// original 2*K physical row pitch. Source is immutable row-major BF16.
pub fn pack_context16_group(
  source : BytesView,
  rows : Int32,
  columns : Int32,
  contiguous~ : Bool = false,
  subtile~ : Bool = false,
) -> Bytes raise TransferError {
  if subtile && !contiguous {
    raise InvalidChunk
  }
  if ![64, 128, 256, 512, 1024].contains(rows) ||
    ![1024, 2048, 3072].contains(columns) ||
    source.length() != rows * columns * 2 {
    raise InvalidChunk
  }
  if subtile {
    return pack_subtile64_group(source, rows, columns)
  }
  let output = Array::make(source.length(), b'\x00')
  let half = columns / 2
  for physical_row in 0..<rows {
    let logical_pair = physical_row % (rows / 2) * 2
    let column_half = physical_row / (rows / 2) * half
    for slot in 0..<(columns / 512) {
      let mut buffer = 0U
      let mut bits = 0
      let mut dst = if contiguous {
        ((column_half / 256 + slot) * (rows / 2) + logical_pair / 2) * 1024
      } else {
        physical_row * columns * 2 + slot * 1024
      }
      for i in 0..<512 {
        let row = logical_pair + i / 256
        let column = column_half + slot * 256 + i % 256
        let src = (row * columns + column) * 2
        let word = source[src].to_uint() | (source[src + 1].to_uint() << 8)
        let exponent = (word >> 7) & 255U
        if exponent < 80U || exponent > 143U {
          raise UnrepresentableE14(index=src / 2, word~)
        }
        let code = (word & 127U) |
          ((word >> 8) & 128U) |
          ((exponent - 80U) << 8)
        buffer = buffer | (code << bits)
        bits += 14
        while bits >= 8 {
          output[dst] = (buffer & 255U).to_byte()
          dst += 1
          buffer = buffer >> 8
          bits -= 8
        }
      }
    }
  }
  Bytes::from_array(output[:])
}
