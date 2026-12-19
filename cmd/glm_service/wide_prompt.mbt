///|
/// The proposal AOT control frame holds exactly 32 committed tokens.
/// A full last stripe still runs the terminal query.
fn ingest_tail(pending : Int32) -> (Int32, Int32) {
  let stripe = (pending - 1) / 32
  (stripe, pending - stripe * 32)
}

///|
/// Preserve graph 0 (first stripe), 1 (prediction), 2 (continuation),
/// and 3 (shard when sharded). Additional prompt-only graphs follow.
fn ingest_queue(stripe : Int32, sharded~ : Bool = true) -> Int32 {
  if stripe == 0 {
    0
  } else if sharded {
    3 + stripe
  } else {
    2 + stripe
  }
}

///|
fn ProposalHead::fill_ingest(
  self : Self,
  history : Array[Int32],
  n : Int32,
  limit : Int32,
) -> Unit raise {
  let buf = self.host
  let position = self.through + n
  buf.unsafe_write_uint32_le(144, 0U)
  buf.unsafe_write_uint32_le(0, n.reinterpret_as_uint())
  buf.unsafe_write_uint32_le(4, self.through.reinterpret_as_uint())
  buf.unsafe_write_uint32_le(8, history[position].reinterpret_as_uint())
  buf.unsafe_write_uint32_le(12, limit.reinterpret_as_uint())
  for i in 0..<n {
    buf.unsafe_write_uint32_le(
      16 + 4 * i,
      history[self.through + i + 1].reinterpret_as_uint(),
    )
  }
  self.context.copy_from_fixed_host(self.control.unwrap(), buf, 0L, 0L, 148L)
}
