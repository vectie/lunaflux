///|
#derive(Debug, Eq)
pub(all) suberror LookupError {
  InvalidBounds
}

///|
pub extend LookupError with @debug.Debug::{to_repr}

///|
pub extend LookupError with Eq::{equal, not_equal}

///|
/// A bounded, allocation-free one-token proposal from committed history only.
/// Longest suffix match wins; ties choose the most recent complete occurrence.
/// The returned token is a draft, never a verified or publishable result.
pub struct PromptLookup {
  priv minimum : Int32
  priv maximum : Int32
  priv lookback : Int32
}

///|
pub fn PromptLookup::new(
  minimum_match~ : Int32,
  maximum_match~ : Int32,
  lookback_tokens~ : Int32,
) -> Self raise LookupError {
  guard minimum_match >= 1 &&
    maximum_match >= minimum_match &&
    maximum_match <= 64 &&
    lookback_tokens >= maximum_match &&
    lookback_tokens <= 65536 else {
    raise InvalidBounds
  }
  { minimum: minimum_match, maximum: maximum_match, lookback: lookback_tokens, }
}

///|
/// `history` contains admitted token IDs through the current emitted seed.
/// Future/reference tokens must never be included in this view. A missing
/// match means ordinary single-token decoding, not an invented fallback.
pub fn PromptLookup::propose(self : Self, history : ArrayView[Int32]) -> Int32? {
  let end = history.length()
  let mut length = self.maximum.min(end - 1)
  while length >= self.minimum {
    let suffix = end - length
    let first = (end - self.lookback).max(0)
    let mut at = suffix - 1
    while at >= first {
      let mut equal = true
      for i in 0..<length {
        if history[at + i] != history[suffix + i] {
          equal = false
          break
        }
      }
      if equal {
        return Some(history[at + length])
      }
      at -= 1
    }
    length -= 1
  }
  None
}
