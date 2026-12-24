///|
/// Deliberately simple reference. Prefer a longer match before trying
/// shorter suffixes, then prefer the latest occurrence.
fn reference_suffix(
  history : ArrayView[Int32],
  source : ArrayView[Int32],
  minimum : Int32,
  lookback : Int32,
  cap : Int32,
) -> Array[Int32] {
  let start = (source.length() - lookback).max(0)
  for n = history.length().min(12); n >= minimum; n = n - 1 {
    for i = source.length() - 1; i >= start + n; i = i - 1 {
      let mut equal = true
      for j in 0..<n {
        if history[history.length() - n + j] != source[i - n + j] {
          equal = false
          break
        }
      }
      if equal {
        return Array::makei((source.length() - i).min(cap), k => source[i + k])
      }
    }
  }
  []
}

///|
test "one pass agrees on boundaries, overlaps, ties and clipped history" {
  for len in [0, 1, 2, 3, 6, 12, 15, 63, 64, 65, 163, 4099] {
    for alphabet in [1, 2, 3, 11, 79] {
      let history = Array::makei(len, i => (i * 29 + i / 13 + i % 5) % alphabet)
      let prediction = Array::makei(len + 3, i => {
        (i * 29 + i / 13 + i % 5) % alphabet
      })
      for minimum in [2, 3, 5, 12, 13] {
        for window in [64, 4096] {
          for cap in [0, 1, 5, 8] {
            let out = FixedArray::make(cap, -1)
            for source in [history, prediction] {
              let expected = reference_suffix(
                history[:],
                source[:],
                minimum,
                window,
                cap.min(5),
              )
              let n = match_continuation(
                history[:],
                source[:],
                minimum,
                5,
                window,
                out,
              )
              assert_eq(n, expected.length())
              for i in 0..<n {
                assert_eq(out[i], expected[i])
              }
            }
          }
        }
      }
    }
  }
}

///|
test "reuse prediction before fallback and preserve a seed-only final step" {
  let drafts = CopyFirstDrafter::new()
  let scratch = FixedArray::make(5, -1)
  let input = FixedArray::make(6, -1)
  let history = [8, 4, 5, 6, 1, 4, 5, 6]
  let step = drafts.prepare_verify_batch(
    6,
    history[:],
    [4, 5, 6, 9, 10],
    [99],
    scratch,
    input,
    max_block=1,
  )
  assert_true(step.used_copy_first)
  assert_eq(step.verify_rows, 2)
  assert_eq(input[1], 9)
  let last = Flash1214SpeculativeStep::from_proposal(7, [], input, copied=false)
  assert_eq(last.verify_rows, 1)
  let n = verify_speculative_batch(last, input[:1], [11], scratch)
  assert_eq(n, 1)
  assert_eq(scratch[0], 11)
}
