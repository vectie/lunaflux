///|
// Qualification/startup only. Count actual compiled descriptors; nothing is
// rendered or authenticated inside the measured proposal loop.
fn gemv_rows2_plan_report(pairs : Array[@qwen.DualVectorDecode]) -> Json raise {
  let plans : Array[Json] = []
  for position, pair in pairs {
    let mut paired = 0L
    let mut serial = 0L
    let mut terms = 0L
    let mut pairs_count = 0L
    let mut odd_rows = 0L
    let mut issue_saved = 0L
    let program = pair.program()
    for c in 0..<program.chunk_count() {
      let bytes = program.chunk(c).unwrap()
      for at in 0..<(bytes.length() / 64) {
        let row = at * 16
        if decode_word(bytes, row) == 5U {
          let flags = decode_word(bytes, row + 10)
          let n = decode_word(bytes, row + 4).to_int64()
          let k = decode_word(bytes, row + 5).to_int64()
          if flags == 4U {
            assert_true(pair.uses_gemv_rows2())
            paired += 1L
            terms += n * k
            pairs_count += n / 2L
            odd_rows += n % 2L
            issue_saved += n / 2L * 2L * k
          } else {
            serial += 1L
          }
        }
      }
    }
    plans.push({
      "position": position,
      "paired_descriptors": paired.to_string(),
      "serial_descriptors": serial.to_string(),
      "paired_terms": terms.to_string(),
      "row_pairs": pairs_count.to_string(),
      "odd_rows": odd_rows.to_string(),
      "issue_cycles_saved_estimate": issue_saved.to_string(),
    })
  }
  {
    "capability": "G2R1",
    "enabled": pairs[0].uses_gemv_rows2(),
    "plans": plans,
    "scope": "Original column order and FP32 rounding. Estimate counts issue edges only; pipeline drains and writeback require physical measurement. No weight traffic change.",
  }
}
