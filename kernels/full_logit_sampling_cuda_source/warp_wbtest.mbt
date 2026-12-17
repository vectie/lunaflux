///|
/// Re-expand the launch descriptors as the warp suffix consumes them.
/// Guard the assumption that no global dependency occurs inside a suffix.
test "shuffle suffixes cover each ordered matching exactly once" {
  for v in [1, 13, 16, 17, 31, 32, 33, 64, 65, 513, 154880] {
    let program = @physical.FullVocabularySamplingProgram::new(
      values=v,
      maximum_rows=4,
      maximum_workspace_bytes=67108864L,
    ).unwrap()
    let (_, n, _) = program.geometry()
    let mut step = 0
    for (width, distance) in program.stages() {
      if n < 32 || distance >= 32 {
        assert_eq(program.stages()[step], (width, distance))
        step += 1
      } else if distance == (width / 2).min(16) {
        for d = distance; d > 0; d = d / 2 {
          assert_eq(program.stages()[step], (width, d))
          for lane in 0..<32 {
            let peer = lane ^ d
            assert_true(peer < 32)
            let first = ((lane & width) == 0) == ((lane & d) == 0)
            let other = ((peer & width) == 0) == ((peer & d) == 0)
            assert_true(first != other)
          }
          step += 1
        }
      }
    }
    assert_eq(step, program.stages().length())
  }
}
