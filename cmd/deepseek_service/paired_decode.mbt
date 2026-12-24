///|
/// The pair has a single GPU stream per rank. g.step protects scratch and
/// the whole draft/verification turn. Only model weights survive a turn.
fn GPU::prepare_paired_decode(g : GPU) -> Unit raise {
  g.buffer("gate_ticket", 333 * 4)
  g.put("gate_ticket", Bytes::make(333 * 4, b'\x00'))
  g.buffer("down_ticket", 40 * 4)
  g.put("down_ticket", Bytes::make(40 * 4, b'\x00'))
  g.buffer("attn_ticket", 6 * 2 * 4)
  g.put("attn_ticket", Bytes::make(6 * 2 * 4, b'\x00'))
  g.buffer("scatter_rms", 6 * 40 * 4)
  g.buffer("scatter_ticket", 6 * 4)
  g.put("scatter_ticket", Bytes::make(6 * 4, b'\x00'))
  g.buffer("gate_down", 6 * 7 * 1152 * 2)
  g.buffer("mix_parts", 160 * 6 * 32 * 4)
  g.buffer("mix_counter", 4)
  g.put("mix_counter", b"\x00\x00\x00\x00")
  g.buffer("verify_msg", 32)
  g.buffer("draft_ids", 4040 * 4 * 4)
  g.launches.clear()
  for l in 0..<40 {
    let qb = "layers.\{l}.attn.wq_b"
    guard g.bits.get(qb).unwrap_or(10) == 10 else {
      fail("unsupported Q-B encoding")
    }
    g.buffer("qb_lane\{l}", 13107200)
    g.emit(
      "pack_qb_lanes",
      128,
      ["shard\{l}", qb, "link", "qb_lane\{l}"],
      20,
      1,
      false,
    )
  }
  let q = g.ctx.create_ordered_kernel_executor(
    g.stream,
    g.launches[:],
    policy=OrderedKernelCaptureRequired,
  )
  defer (q.close() catch { _ => () })
  g.launches.clear()
  q.launch_captured()
  q.record_completion()
  finish(q)
  g.emit("verify_descriptor", 1, ["link", "verify_msg"], 1, 1, false)
  g.graphs["verify_descriptor"] = g.ctx.create_ordered_kernel_executor(
    g.stream,
    g.launches[:],
    policy=OrderedKernelCaptureRequired,
  )
  g.launches.clear()
}

///|
/// Pre-capture decode graphs (DSpark + rows=6 across all pos_bands) for the
/// primary compact lane (1 when multi-lane) and lane 0 at startup so the first
/// real decode request never stalls on cold CUDA graph capture or rank skew.
fn GPU::precapture_decode(g : GPU, rank : Int32) -> Unit raise {
  let saved_lane = g.lane
  let lanes = if g.lanes.length() > 1 { [0, 1] } else { [0] }
  for lane in lanes {
    g.lane = lane
    ignore(g.dspark_plan())
    for item in [(0, false), (128, false), (512, true), (2048, true)] {
      ignore(g.plan(rank, 6, item.1, true, false, item.0, 40))
    }
  }
  g.lane = saved_lane
}

///|
/// There is exactly one fixed-size follow-up to each neural draft. No
/// session owns the wire while streaming to HTTP or waiting for its turn.
fn GPU::verify_descriptor(g : GPU, payload : Bytes) -> Bytes raise {
  if g.tp == 0 {
    guard payload.length() >= 12 && payload.length() <= 32 else {
      fail("bad verification size")
    }
    let buf = FixedArray::make(32, b'\x00')
    buf.blit_from_bytes(0, payload, 0, payload.length())
    g.put("verify_msg", Bytes::from_array(buf[:]))
  }
  let graph = g.graphs["verify_descriptor"]
  graph.launch_captured()
  graph.record_completion()
  finish(graph)
  if g.tp == 1 {
    g.get("verify_msg")
  } else {
    b""
  }
}

///|
/// Return Rank 1 from its RoCE fast-path loop back to TCP command dispatch
/// whenever Rank 0 needs to send a non-draft command (prefill, control, copy).
fn GPU::exit_roce_wait(g : GPU) -> Unit raise {
  if g.roce_wait {
    g.roce_wait = false
    ignore(g.verify_descriptor(Bytes::make(12, b'\x00')))
  }
}

///|
/// Safety watchdog: if Rank 1 has been parked in the RoCE spin-wait for >= 2s
/// (e.g., slow HTTP client backpressure mid-stream), return it to TCP idle well
/// before the 30B-cycle (~12.1s) GPU watchdog can fire.
async fn GPU::roce_idle_loop(g : GPU) -> Unit {
  while true {
    @async.sleep(1000)
    if g.roce_wait && @env.now() - g.roce_since >= 2000UL {
      g.step.acquire()
      defer g.step.release()
      if g.roce_wait && @env.now() - g.roce_since >= 2000UL {
        g.exit_roce_wait() catch {
          e => {
            g.peer_healthy = false
            println("TP RoCE idle watchdog failed: \{e}")
            @env.exit(1)
          }
        }
      }
    }
  }
}

///|
fn verify_followup(
  msg : Bytes,
  lane : Int32,
  pos : Int32,
  seed : Int32,
) -> Array[Int32] raise {
  guard msg.length() == 32 && le(msg, 0) == pos else {
    fail("mismatched verification position")
  }
  let word = le(msg, 4)
  let rows = word & 0x1fff
  guard rows >= 1 &&
    rows <= 6 &&
    valid_tp(pos, rows) &&
    word == lane_word(0x10000 | rows, lane) &&
    le(msg, 8) == seed else {
    fail("mismatched verification turn")
  }
  Array::makei(rows, i => le(msg, 8 + 4 * i))
}
