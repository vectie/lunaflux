///|
test "drafts come only from a completed occurrence in the visible prefix" {
  let lookup = @prompt_lookup.PromptLookup::new(
    minimum_match=2,
    maximum_match=4,
    lookback_tokens=32,
  )
  assert_eq(lookup.propose([]), None)
  assert_eq(lookup.propose([1, 2]), None)
  assert_eq(lookup.propose([1, 2, 3, 8, 1, 2]), Some(3))
  // The same complete future transcript is sliced at the actual frontier.
  let transcript = [1, 2, 3, 8, 1, 2, 9]
  assert_eq(lookup.propose(transcript[:6]), Some(3))
  assert_eq(lookup.propose(transcript[:7]), None)
  assert_eq(lookup.propose([1, 2, 3, 7, 1, 2, 4, 8, 1, 2]), Some(4))
  assert_eq(lookup.propose([1, 2, 3, 7, 2, 3, 8, 1, 2, 3]), Some(7))
}

///|
test "prompt lookup bounds and overlaps are explicit" {
  let lookup = @prompt_lookup.PromptLookup::new(
    minimum_match=2,
    maximum_match=2,
    lookback_tokens=4,
  )
  assert_eq(lookup.propose([1, 2, 3, 4, 5, 6, 1, 2]), None)
  assert_eq(lookup.propose([7, 7, 7]), Some(7))
  try
    @prompt_lookup.PromptLookup::new(
      minimum_match=0,
      maximum_match=2,
      lookback_tokens=4,
    )
  catch {
    @prompt_lookup.LookupError::InvalidBounds => ()
  } noraise {
    _ => fail("invalid match admitted")
  }
}
