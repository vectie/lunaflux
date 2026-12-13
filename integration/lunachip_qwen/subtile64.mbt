///|
// E144 keeps the 256-column stripe boundary but orders four ready subtiles.
// Each logical 1 KiB slot encodes eight rows x 64 columns into 896 bytes.
fn pack_subtile64_group(
  source : BytesView,
  rows : Int32,
  columns : Int32,
) -> Bytes raise TransferError {
  let output = Array::make(source.length(), b'\x00')
  for tile in 0..<(columns / 64) {
    for row_block in 0..<(rows / 8) {
      let mut dst = (tile * (rows / 8) + row_block) * 1024
      let mut buffer = 0U
      let mut bits = 0
      for lane in 0..<8 {
        for column in 0..<64 {
          let src = ((row_block * 8 + lane) * columns + tile * 64 + column) * 2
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
  }
  Bytes::from_array(output[:])
}
