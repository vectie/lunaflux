///|
/// Preserve instruction bytes and existing HALT segment boundaries. The
/// controller's 16-bit launch count still applies to every individual chain.
fn speculative_chains(
  chunks : Array[ResidentProgram],
) -> Array[ResidentProgram] raise {
  guard !chunks.is_empty() else { fail("empty speculative program") }
  let result : Array[ResidentProgram] = []
  let mut group : Array[ResidentProgram] = []
  let mut count = 0
  let mut next = chunks[0].address
  for i, chunk in chunks {
    guard chunk.address == next &&
      chunk.count >= 1 &&
      chunk.count <= 2048 &&
      (i + 1 == chunks.length() || chunk.count == 2048) else {
      fail("unpacked speculative program")
    }
    if count + chunk.count > 65535 {
      result.push(packed_chain(group))
      group = []
      count = 0
    }
    group.push(chunk)
    count += chunk.count
    next += chunk.count.to_uint64() * 64UL
  }
  result.push(packed_chain(group))
  result
}

///|
/// Host totals, not a synthetic hardware snapshot. Every raw launch receipt
/// remains in SpeculativeSample.launches, including its generation and count.
#derive(ToJson)
priv struct SpeculativeCycles {
  core_cycles : UInt64
  loader_cycles : UInt64
  chain_cycles : UInt64
}

///|
fn speculative_cycles(launches : Array[CycleSnapshot]) -> SpeculativeCycles {
  {
    core_cycles: launches.fold(init=0UL, (n, s) => n + s.core_cycles),
    loader_cycles: launches.fold(init=0UL, (n, s) => n + s.loader_cycles),
    chain_cycles: launches.fold(init=0UL, (n, s) => {
      n + s.chain_cycles.unwrap().to_uint64()
    }),
  }
}

///|
/// No host-visible token is committed until every chain succeeds. HALT ends
/// an atomic instruction, and the two scratch/KV contexts survive relaunch.
async fn Jtag::speculative_execute(
  self : Self,
  programs : Array[ResidentProgram],
  previous : UInt32,
) -> Array[CycleSnapshot] {
  assert_true(!programs.is_empty())
  let snapshots : Array[CycleSnapshot] = []
  let mut sequence = previous
  for program in programs {
    let snapshot = self.resident_execute(program, sequence, chain=true)
    snapshots.push(snapshot)
    sequence = snapshot.sequence
  }
  snapshots
}
