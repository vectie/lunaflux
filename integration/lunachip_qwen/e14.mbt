///|
/// Exact E141 startup packing: each original 1024-byte slot contains 512
/// little-endian fourteen-bit codes in 896 bytes, then 128 zero pad bytes.
/// Addresses and row pitches stay unchanged. No arithmetic is performed on
/// weights. Reject out-of-window exponents before returning any payload.
pub fn pack_e14_slots(source : BytesView) -> Bytes raise TransferError {
  if source.is_empty() ||
    source.length() % 1024 != 0 ||
    source.length() > 1048576 {
    raise InvalidChunk
  }
  let output = Array::make(source.length(), b'\x00')
  for slot in 0..<(source.length() / 1024) {
    let mut buffer = 0U
    let mut bits = 0
    let mut byte = slot * 1024
    for i in 0..<512 {
      let offset = slot * 1024 + 2 * i
      let word = source[offset].to_uint() | (source[offset + 1].to_uint() << 8)
      let exponent = (word >> 7) & 255U
      if exponent < 80U || exponent > 143U {
        raise UnrepresentableE14(index=offset / 2, word~)
      }
      let code = (word & 127U) | ((word >> 8) & 128U) | ((exponent - 80U) << 8)
      buffer = buffer | (code << bits)
      bits += 14
      while bits >= 8 {
        output[byte] = (buffer & 255U).to_byte()
        byte += 1
        buffer = buffer >> 8
        bits -= 8
      }
    }
    // 512*14 is byte aligned; the initialized tail remains canonical zeros.
  }
  Bytes::from_array(output[:])
}
