///|
test "paged text replay never consumes or publishes shared KV" {
  for n in [CHUNK + 1, 4859, 9500, 31395, INPUT_LIMIT] {
    assert_true(replay_safe(n, 0, true, false, None, 0))
    assert_false(replay_safe(n, CHUNK, true, false, None, 0))
    assert_false(replay_safe(n, 0, false, false, None, 0))
    assert_false(replay_safe(n, 0, true, true, None, 0))
    assert_false(replay_safe(n, 0, true, false, Some("prior"), 0))
    assert_false(replay_safe(n, 0, true, false, None, CHUNK))
  }
  assert_false(replay_safe(CHUNK, 0, true, false, None, 0))
}
