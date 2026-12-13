///|
fn descriptor_word(bytes : Bytes, at : Int32) -> UInt32 {
  bytes[at].to_uint() |
  (bytes[at + 1].to_uint() << 8) |
  (bytes[at + 2].to_uint() << 16) |
  (bytes[at + 3].to_uint() << 24)
}

///|
// PreparedProgram only contains validated instructions. Restrict hints to the
// versioned adaptive layout and one existing 1024-row fill geometry.
fn descriptor_prefetch_eligible(bytes : Bytes, at : Int32) -> Bool {
  let n = descriptor_word(bytes, at + 16)
  let k = descriptor_word(bytes, at + 20)
  let address = descriptor_word(bytes, at + 32).to_uint64()
  descriptor_word(bytes, at) == 4U &&
  descriptor_word(bytes, at + 40) == 8U &&
  n >= 1024U &&
  n <= 4096U &&
  n % 1024U == 0U &&
  (k == 1024U || k == 2048U || k == 3072U) &&
  address % 2048UL == 0UL &&
  address + 524288UL <= 0x7ff00000UL
}

///|
/// Add bounded DPF1 hints after final concatenation and chunking. No opcode,
/// operands, arithmetic ordering, weight layout or chunk boundary changes.
/// The caller must admit the DPF1 hardware capability before execution.
pub fn PreparedProgram::with_descriptor_prefetch(self : Self) -> Self {
  if self.descriptor_prefetches != 0 {
    return self
  }
  let chunks : Array[Bytes] = []
  let mut count = 0
  for chunk in self.chunks {
    let bytes = chunk.to_array()
    for pc in 0..<(chunk.length() / 64 - 2) {
      let at = pc * 64
      let next = at + 64
      if !descriptor_prefetch_eligible(chunk, at) ||
        !descriptor_prefetch_eligible(chunk, next) ||
        descriptor_word(chunk, at + 20) != descriptor_word(chunk, next + 20) {
        continue
      }
      let hint = [
        0x44504631U,
        descriptor_word(chunk, next + 32),
        descriptor_word(chunk, next + 16),
        descriptor_word(chunk, next + 20),
        8U,
      ]
      for j, word in hint {
        for byte in 0..<4 {
          bytes[at + 44 + j * 4 + byte] = (word >> (byte * 8)).to_byte()
        }
      }
      count += 1
    }
    chunks.push(Bytes::from_array(bytes[:]))
  }
  {
    ..self,
    chunks: ReadOnlyArray::from_array(chunks),
    descriptor_prefetches: count,
  }
}

///|
/// Startup-planned opportunities, not a hardware hit counter.
pub fn PreparedProgram::descriptor_prefetch_count(self : Self) -> Int32 {
  self.descriptor_prefetches
}
