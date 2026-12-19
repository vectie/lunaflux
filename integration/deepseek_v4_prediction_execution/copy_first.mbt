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

///|
/// Zero-allocation speculative step descriptor for DeepSeek-V4.1-Flash-1214
/// (`CopyFirstDrafter` + DSpark `block_size = 5` -> `verify_rows <= 6`).
pub struct Flash1214SpeculativeStep {
  draft_count : Int32
  verify_rows : Int32
  used_copy_first : Bool
}

///|
/// Build a single-pass `verify_rows = draft_count + 1` (up to 6) verification
/// batch into `verify_tokens` from `seed_token` + `CopyFirstDrafter` (or
/// `dspark_fallback` tokens if copy-first finds no n-gram match).
pub fn CopyFirstDrafter::prepare_verify_batch(
  self : Self,
  seed_token : Int32,
  history : ArrayView[Int32],
  prediction : ArrayView[Int32],
  dspark_fallback : ArrayView[Int32],
  draft_scratch : FixedArray[Int32],
  verify_tokens : FixedArray[Int32],
  max_block~ : Int32 = 5,
) -> Flash1214SpeculativeStep {
  verify_tokens[0] = seed_token
  let cap = if max_block > 5 { 5 } else if max_block < 1 { 1 } else { max_block }
  let copied = self.propose(history, prediction, draft_scratch)
  if copied > 0 {
    let take = if copied > cap { cap } else { copied }
    for i = 0; i < take; i = i + 1 {
      verify_tokens[i + 1] = draft_scratch[i]
    }
    return { draft_count: take, verify_rows: take + 1, used_copy_first: true }
  }
  let fb = if dspark_fallback.length() > cap { cap } else { dspark_fallback.length() }
  for i = 0; i < fb; i = i + 1 {
    verify_tokens[i + 1] = dspark_fallback[i]
  }
  { draft_count: fb, verify_rows: fb + 1, used_copy_first: false }
}

///|
/// Greedy-verify `target_tokens[0..step.verify_rows]` against
/// `verify_tokens[1..step.verify_rows]`, writing committed tokens into
/// `committed_out` without heap allocation. Returns total emitted tokens (`1..=6`).
pub fn verify_speculative_batch(
  step : Flash1214SpeculativeStep,
  verify_tokens : ArrayView[Int32],
  target_tokens : ArrayView[Int32],
  committed_out : FixedArray[Int32],
) -> Int32 {
  let mut emitted = 0
  for i = 0; i < step.draft_count; i = i + 1 {
    let predicted = target_tokens[i]
    committed_out[emitted] = predicted
    emitted += 1
    if predicted != verify_tokens[i + 1] {
      return emitted
    }
  }
  // All drafted tokens matched; emit the bonus token from the last verified row.
  committed_out[emitted] = target_tokens[step.draft_count]
  emitted + 1
}
