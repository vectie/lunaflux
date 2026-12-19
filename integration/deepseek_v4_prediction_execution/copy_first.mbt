///|
/// Zero-allocation Copy-First speculative drafter (`COPY_FIRST=1`,
/// `PREDICTION=1`) for DeepSeek-V4.1-Flash. Checks an OpenAI `prediction`
/// token buffer first, then falls back to prompt n-gram lookback before
/// invoking neural DSpark/MTP drafting.
pub struct CopyFirstDrafter {
  priv min_match : Int32
  priv max_draft : Int32
  priv lookback : Int32
  priv copy_first : Bool
}

///|
pub fn CopyFirstDrafter::new(
  min_match~ : Int32 = 3,
  max_draft~ : Int32 = 7,
  lookback~ : Int32 = 4096,
  copy_first~ : Bool = true,
) -> CopyFirstDrafter {
  {
    min_match: if min_match < 2 { 2 } else { min_match },
    max_draft: if max_draft < 1 {
      1
    } else if max_draft > 8 {
      8
    } else {
      max_draft
    },
    lookback: if lookback < 64 { 64 } else { lookback },
    copy_first,
  }
}

///|
/// Match the tail of `history[0..history_len]` against `source[0..source_len]`
/// and write up to `self.max_draft` continuation tokens into `out`.
/// Returns the number of drafted tokens (0 if no match).
fn match_continuation(
  history : ArrayView[Int32],
  source : ArrayView[Int32],
  min_match : Int32,
  max_draft : Int32,
  lookback : Int32,
  out : FixedArray[Int32],
) -> Int32 {
  let hlen = history.length()
  let slen = source.length()
  if hlen < min_match || slen <= min_match {
    return 0
  }
  let start = if slen > lookback { slen - lookback } else { 0 }
  let max_n = if hlen < 12 { hlen } else { 12 }
  for n = max_n; n >= min_match; n = n - 1 {
    let limit = slen - n - 1
    for pos = limit; pos >= start; pos = pos - 1 {
      let mut ok = true
      for j = 0; j < n; j = j + 1 {
        if source[pos + j] != history[hlen - n + j] {
          ok = false
          break
        }
      }
      if ok {
        let avail = slen - (pos + n)
        let take = if avail < max_draft { avail } else { max_draft }
        let take = if take < out.length() { take } else { out.length() }
        for k = 0; k < take; k = k + 1 {
          out[k] = source[pos + n + k]
        }
        return take
      }
    }
  }
  0
}

///|
/// Propose draft tokens into `out` without heap allocation.
/// When `copy_first` is enabled and `prediction` is non-empty, checks the
/// OpenAI `prediction` buffer before falling back to prompt n-gram lookup.
pub fn CopyFirstDrafter::propose(
  self : Self,
  history : ArrayView[Int32],
  prediction : ArrayView[Int32],
  out : FixedArray[Int32],
) -> Int32 {
  if self.copy_first && !prediction.is_empty() {
    let n = match_continuation(
      history,
      prediction,
      self.min_match,
      self.max_draft,
      prediction.length(),
      out,
    )
    if n > 0 {
      return n
    }
  }
  match_continuation(
    history,
    history,
    self.min_match,
    self.max_draft,
    self.lookback,
    out,
  )
}
