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
  let index = self.continuation(history)
  if index < 0 {
    None
  } else {
    Some(history[index])
  }
}

///|
/// Copy a continuation into caller-owned storage. If the match overlaps
/// the suffix, its known period supplies additional draft tokens. Never
/// inspect uncommitted storage beyond the supplied view.
pub fn PromptLookup::copy_continuation(
  self : Self,
  history : ArrayView[Int32],
  draft : Array[Int32],
  limit~ : Int32,
) -> Int32 {
  let count = limit.min(draft.length()).max(0)
  if count == 0 {
    return 0
  }
  let at = self.continuation(history)
  if at < 0 {
    return 0
  }
  let period = history.length() - at
  for i in 0..<count {
    draft[i] = history[at + i % period]
  }
  count
}

///|
fn PromptLookup::continuation(self : Self, history : ArrayView[Int32]) -> Int32 {
  let end = history.length()
  let first = (end - self.lookback).max(0)
  let mut best = self.minimum - 1
  let mut result = -1
  let mut at = end - 1
  while at - first > best {
    let mut length = 0
    while length < self.maximum &&
          length < at - first &&
          history[at - length - 1] == history[end - length - 1] {
      length += 1
    }
    if length > best {
      best = length
      result = at
      if length == self.maximum {
        break
      }
    }
    at -= 1
  }
  result
}

///|
test "bounded history chooses longest, latest and handles overlap" {
  let lookup = PromptLookup::new(
    minimum_match=2,
    maximum_match=4,
    lookback_tokens=12,
  )
  let draft = Array::make(4, -1)
  assert_eq(lookup.copy_continuation([1, 2, 1, 2], draft, limit=4), 4)
  assert_eq(draft, [1, 2, 1, 2])
  assert_eq(
    lookup.copy_continuation([3, 4, 5, 6, 4, 5, 7, 3, 4, 5], draft, limit=2),
    2,
  )
  assert_eq(draft, [6, 4, 1, 2])
  assert_eq(lookup.propose([1, 2, 3, 1, 2, 4, 1, 2]), Some(4))
  assert_eq(lookup.propose([]), None)
}
