///|
/// Transpose 32 words x 32 vectors of 8 halfs in each TP shard on upload.
/// A warp then reads consecutive vectors for the same inner dimension.
/// Both the 16 MiB staging buffer and 64640-word half end on a tile.
fn pack_markov_rows(block : FixedArray[Byte], bytes : Int32) -> Unit raise {
  let tile = 32 * 32 * 16
  guard bytes > 0 && bytes <= block.length() && bytes % tile == 0 else {
    fail("incomplete Markov tile")
  }
  let tmp = FixedArray::make(16, b'\x00')
  for base = 0; base < bytes; base = base + tile {
    for row in 1..<32 {
      for col in 0..<row {
        let a = base + (row * 32 + col) * 16
        let b = base + (col * 32 + row) * 16
        block.blit_to(tmp, src_offset=a, dst_offset=0, len=16)
        block.blit_to(block, src_offset=b, dst_offset=a, len=16)
        tmp.blit_to(block, src_offset=0, dst_offset=b, len=16)
      }
    }
  }
}
