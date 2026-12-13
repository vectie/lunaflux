///|
fn completed_chain(
  owner : @device.LaunchOwner,
  previous : UInt32,
  descriptors : Int32,
) -> Unit raise {
  let sequence = owner.begin(previous, descriptors, chain=true)
  assert_true(
    owner.observe(sequence, sequence, 5U, 0U, descriptors.reinterpret_as_uint()),
  )
}

///|
test "resident counter contracts retain every launch and statistics edge" {
  for registered in [false, true] {
    let owner = @device.LaunchOwner::new()
    assert_eq(owner.chain_timing(), None)
    for i, descriptors in [1, 2048, 2049, 65535] {
      completed_chain(owner, i.reinterpret_as_uint(), descriptors)
      let segments = ((descriptors + 2047) / 2048).reinterpret_as_uint()
      let overhead = if registered { 2U * segments + 1U } else { segments }
      owner.observe_chain_cycles(14UL, 1000UL, 1014U + overhead, segments)
      if registered {
        assert_true(owner.chain_timing() is Some(RegisteredLaunchAndStatistics))
      } else {
        assert_true(owner.chain_timing() is Some(DirectLaunch))
      }
    }
  }
}

///|
test "invalid resident counters and changing contracts poison the launch owner" {
  for
    (core, loader, elapsed, segments) in [
      (14UL, 1000UL, 1014U, 2U), // omitted controller time
      (14UL, 1000UL, 1017U, 2U), // unknown pipeline combination
      (14UL, 1000UL, 1020U, 2U), // unaccounted idle time
      (14UL, 1000UL, 1016U, 1U), // wrong completed-segment count
      (0UL, 1000UL, 1002U, 2U),
      (14UL, 0UL, 16U, 2U),
      (18446744073709551615UL, 1000UL, 1016U, 2U),
      (14UL, 18446744073709551615UL, 1016U, 2U),
    ] {
    let owner = @device.LaunchOwner::new()
    completed_chain(owner, 0U, 2049)
    try owner.observe_chain_cycles(core, loader, elapsed, segments) catch {
      LaunchMismatch => ()
      _ => fail("wrong counter failure")
    } noraise {
      _ => fail("invalid counter accepted")
    }
    try owner.begin(1U, 2049, chain=true) catch {
      InvalidState => ()
      _ => fail("wrong invalidation failure")
    } noraise {
      _ => fail("counter failure did not invalidate")
    }
  }
  for first in [1016U, 1019U] {
    let owner = @device.LaunchOwner::new()
    completed_chain(owner, 0U, 2049)
    owner.observe_chain_cycles(14UL, 1000UL, first, 2U)
    completed_chain(owner, 1U, 2049)
    let changed = if first == 1016U { 1019U } else { 1016U }
    try owner.observe_chain_cycles(14UL, 1000UL, changed, 2U) catch {
      LaunchMismatch => ()
      _ => fail("wrong profile drift failure")
    } noraise {
      _ => fail("profile changed inside one connection")
    }
  }
}
