///|
// Startup-only plan evidence. Counts come from the exact chunks published to
// DDR, rather than the cost model used to select SLD1. No timed-path work.
fn shared_load_plan_report(pairs : Array[@qwen.DualVectorDecode]) -> Json raise {
  let rows : Array[Json] = []
  for position, pair in pairs {
    let program = pair.program()
    let chunks : Array[Json] = []
    let mut shared = 0L
    let mut shared_words = 0L
    let mut shared_requests = 0L
    let mut direct = 0L
    let mut direct_words = 0L
    let mut direct_requests = 0L
    let mut indirect = 0L
    let mut descriptors = 0L
    for c in 0..<program.chunk_count() {
      let bytes = program.chunk(c).unwrap()
      chunks.push({
        "chunk": c,
        "bytes": bytes.length(),
        "sha256": @crypto.bytes_to_hex_string(@crypto.sha256(bytes)),
      })
      descriptors += (bytes.length() / 64).to_int64()
      for pc in 0..<(bytes.length() / 64) {
        let at = pc * 16
        if decode_word(bytes, at) != 14U {
          continue
        }
        let flags = decode_word(bytes, at + 10)
        let n = decode_word(bytes, at + 4).to_int64()
        if flags == 0U || flags == 3U {
          let address = decode_word(bytes, at + 8).to_int64()
          assert_eq(address % 4L, 0L)
          let head = if address % 128L == 0L {
            0L
          } else {
            n.min((128L - address % 128L) / 4L)
          }
          let remaining = n - head
          let requests = head + remaining / 32L + remaining % 32L
          direct += 1L
          direct_words += n
          direct_requests += requests
          if flags == 3U {
            assert_true(pair.uses_shared_load())
            assert_eq(decode_word(bytes, at + 15), 0U)
            shared += 1L
            shared_words += n
            shared_requests += requests
          }
        } else {
          indirect += 1L
        }
      }
    }
    rows.push({
      "position": position,
      "descriptors_including_halts": descriptors,
      "direct_load_descriptors": direct,
      "direct_load_words": direct_words,
      "direct_load_ddr_requests": direct_requests,
      "shared_load_descriptors": shared,
      "shared_load_words": shared_words,
      "shared_load_ddr_requests": shared_requests,
      "indirect_or_bf16_load_descriptors": indirect,
      "chunks": chunks,
    })
  }
  {
    "enabled": pairs[0].uses_shared_load(),
    "capability": "SLD1",
    "plans": rows,
    "scope": "Exact compiled pair chunks. Shared counts are a subset of direct counts; one shared LOAD saves one identical logical LOAD and its scratch write traversal. Request count uses 128B aligned bodies and scalar requests for each unaligned head/tail word. No cross-request cache or claim of physical bus timing.",
  }
}
