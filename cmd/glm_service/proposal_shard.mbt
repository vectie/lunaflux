///|
/// The second rank owns one half of the Q4 table, BF16 scale/bias pairs,
/// logits and fixed scratch only. Both ranks borrow their local target rows.
let shard_budget : Int64 = 176L * 1048576L

///|
priv struct ProposalShard {
  row : FixedArray[Byte]
  reply : FixedArray[Byte]
  winner : FixedArray[Byte]
  mut input : @device.Allocation?
}

///|
fn ProposalShard::new() -> ProposalShard {
  {
    row: FixedArray::make(8192, b'\x00'),
    reply: FixedArray::make(8, b'\x00'),
    winner: FixedArray::make(8, b'\x00'),
    input: None,
  }
}

///|
fn ProposalHead::pack_shard(
  self : Self,
  weight : @device.Allocation,
  stream : @device.Stream,
  upper? : @device.Allocation,
) -> (@device.Allocation, @device.Allocation) raise {
  guard weight.byte_count() == 77440L * 8192L else {
    fail("Q4 vocabulary shard shape")
  }
  let tables = match upper {
    Some(w) => [weight, w]
    None => [weight]
  }
  let words = self.alloc(77440L * 2048L * tables.length().to_int64())
  let params = self.alloc(77440L * 256L * tables.length().to_int64())
  let prepare = self.aot.load_function(@utf8.encode("lf_pack_vocab4"))
  self.functions.push(prepare)
  for i, table in tables {
    guard table.byte_count() == weight.byte_count() else {
      fail("Q4 table height")
    }
    prepare.launch_synchronous(
      @device.KernelLaunchDimensions::new(
        grid_x=77440,
        grid_y=1,
        grid_z=1,
        block_x=256,
        block_y=1,
        block_z=1,
        shared_memory_bytes=0,
      ),
      @device.KernelArguments::new(
        [table, words, params].mapi((j, a) => {
          let half = if j == 0 {
            a.byte_count()
          } else {
            a.byte_count() / tables.length().to_int64()
          }
          @device.KernelArgument::device_region(
            a,
            offset=if j == 0 { 0L } else { i.to_int64() * half },
            byte_count=half,
            alignment=4L,
          )
        }),
      ),
      stream,
    )
  }
  (words, params)
}

///|
fn ProposalHead::bind_shard(
  self : Self,
  shard : ProposalShard,
  input : @device.Allocation,
  words : @device.Allocation,
  params : @device.Allocation,
  stream : @device.Stream,
) -> Unit raise {
  shard.input = Some(input)
  let logits = self.alloc(77440L * 4L)
  let ids = self.alloc(256L * 4L)
  self.op("vocab4", 9680, 1, [input, words, params, logits])
  self.op("shard_blocks", 256, 1, [logits, ids])
  self.op("shard_best", 1, 1, [logits, ids, self.result.unwrap()])
  self.seal(stream)
}

///|
/// The existing rendezvous socket is idle after the ready handshake. One
/// prediction at a time, in stream order. No immutable alias escapes the
/// awaited write, and no draft payload enters the target control protocol.
async fn shard_send(peer : @socket.Tcp, data : FixedArray[Byte]) -> Unit {
  let bytes = data.unsafe_reinterpret_as_bytes()
  for pos = 0; pos < data.length(); {
    let n = peer.write_once(bytes, offset=pos, len=data.length() - pos)
    guard n > 0 else { fail("short Q4 write") }
    continue pos + n
  }
}

///|
async fn shard_receive(peer : @socket.Tcp, data : FixedArray[Byte]) -> Bool {
  for pos = 0; pos < data.length(); {
    let n = peer.read(data, offset=pos, max_len=data.length() - pos)
    if n == 0 && pos == 0 {
      return false
    }
    guard n > 0 else { fail("short Q4 read") }
    continue pos + n
  }
  true
}

///|
async fn ProposalHead::serve_shard(
  self : Self,
  peer : @socket.Tcp,
  shard : ProposalShard,
) -> Unit {
  while shard_receive(peer, shard.row) {
    self.context.copy_from_fixed_host(
      shard.input.unwrap(),
      shard.row,
      0L,
      0L,
      8192L,
    )
    launch_head(self.queues[0])
    finish_head(self.queues[0])
    self.context.copy_to_fixed_host(
      self.result.unwrap(),
      shard.reply,
      0L,
      0L,
      8L,
    )
    shard_send(peer, shard.reply)
  }
}

///|
fn shard_winner(lo : Bytes, hi : Bytes) -> Int32 raise {
  let low = lo.unsafe_read_uint32_le(4)
  let high = hi.unsafe_read_uint32_le(4)
  guard low < 77440U && high < 77440U else { fail("invalid Q4 draft winner") }
  if lo.unsafe_read_uint32_le(0) >= hi.unsafe_read_uint32_le(0) {
    low.reinterpret_as_int()
  } else {
    high.reinterpret_as_int() + 77440
  }
}

///|
async fn ProposalHead::predict_shard(
  self : Self,
  peer : @socket.Tcp,
  shard : ProposalShard,
) -> Int32 {
  let start = self.clock.now_millis()
  self.context.copy_to_fixed_host(
    shard.input.unwrap(),
    shard.row,
    0L,
    0L,
    8192L,
  )
  // A peer may still be waking up to receive the row. Put it on the
  // wire before dispatching the local vocabulary graph. No local graph
  // needs retiring if the first write fails.
  if self.send_shard_first {
    shard_send(peer, shard.row)
    launch_head(self.queues[3])
  } else {
    launch_head(self.queues[3])
    shard_send(peer, shard.row)
  }
  self.send_ms += self.clock.now_millis() - start
  finish_head(self.queues[3])
  self.context.copy_to_fixed_host(
    self.result.unwrap(),
    shard.winner,
    0L,
    0L,
    8L,
  )
  let waiting = self.clock.now_millis()
  guard shard_receive(peer, shard.reply) else { fail("Q4 peer closed") }
  let done = self.clock.now_millis()
  self.shard_ms += done - start
  self.wait_ms += done - waiting
  self.shard_calls += 1
  shard_winner(
    shard.winner.unsafe_reinterpret_as_bytes(),
    shard.reply.unsafe_reinterpret_as_bytes(),
  )
}

///|
test "ordered shard keys preserve low token ties and upper vocabulary offsets" {
  let lo = b"\x00\x00\x00\x80\x02\x00\x00\x00"
  assert_eq(shard_winner(lo, lo), 2)
  assert_eq(shard_winner(lo, b"\x01\x00\x00\x80\x7f\x2e\x01\x00"), 154879)
  assert_eq(shard_winner(lo, b"\xff\xff\xff\x7f\x00\x00\x00\x00"), 2)
}

///|
test "sharded head is exclusive to MTP and independent of direct experts" {
  let p = execution_policy({
    "draft_sharded_q4": true,
    "send_shard_first": true,
    "expert_transport": "bf16-direct",
    "verification": {
      "method": "mtp",
      "maximum_rows": 3,
      "dynamic": true,
      "retain_first": true,
      "minimum_match": 4,
      "maximum_match": 12,
      "lookback_tokens": 4096,
    },
  })
  assert_true(
    p.send_shard_first && p.draft_sharded_q4 && p.transport is IndexedRows,
  )
  assert_true(
    service_index_scoring({ "index_scoring": "prefix-dense-e4m3" })
    is PrefixDenseE4M3,
  )
  try execution_policy({ "draft_sharded_q4": true }) catch {
    _ => ()
  } noraise {
    _ => fail("accepted missing MTP")
  }
}
