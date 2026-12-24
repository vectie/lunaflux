///|
/// The last full-rate compressed store has one KiB per position.
/// The non-paged fallback borrows its tail for private rings and carry,
/// so a long request must be exclusive in that mode. With paging enabled,
/// the rings and compact slots are separate from the full-size arena.
const RING_BYTES : Int32 = 1024 * 1024

///|
const CARRY_BYTES : Int32 = CHUNK / 2 * 4096

///|
const SIDE_BYTES : Int32 = 43 * RING_BYTES + 4 * CARRY_BYTES

///|
const MAX_LANES = 8

///|
// Measured from publication or successful extension, never from a lookup.
const PREFIX_TTL_MS : UInt64 = 24UL * 60UL * 60UL * 1000UL

///|
fn shared_tokens(width : Int32) -> Int32 {
  (CAPACITY - (width - 1) * (SIDE_BYTES / 1024)) / width / CHUNK * CHUNK
}

///|
fn GPU::init_lanes(g : GPU, width : Int32, paged~ : Bool) -> Unit raise {
  let rings = []
  for i in 0..<40 {
    rings.push("window\{i}")
  }
  for m in 0..<3 {
    rings.push("mtp_ring\{m}")
  }
  for l in [2, 8, 14, 20] {
    rings.push("carry\{l}")
  }
  let sides = []
  if paged {
    sides.push(rings.map(fn(k) { g.buffers[k] }))
  }
  let size = shared_tokens(width)
  for lane in 1..<width {
    let view = Map([])
    if paged {
      let side = []
      for k in rings {
        let n = g.buffers[k].byte_count()
        let a = g.allocate(n)
        view[k] = region(a, 0L, n)
        side.push(a)
      }
      if g.dec.fp8_kv {
        for i in 0..<40 {
          let k = "window_fp8_\{i}"
          let n = g.buffers[k].byte_count()
          let a = g.allocate(n)
          view[k] = region(a, 0L, n)
        }
        for l in [2, 8, 14, 20] {
          let rows = if l == 20 { size } else { size / 2 }
          let n = (rows * 528).to_int64()
          let a = g.allocate(n)
          view["cache_fp8_\{l}"] = region(a, 0L, n)
        }
      }
      sides.push(side)
      let planes = []
      g.batch.compact.push(planes)
      for l in [2, 8, 14, 20] {
        let rows = if l == 20 { size } else { size / 2 }
        for (k, stride) in [("cache\{l}", 1024), ("keys\{l}", 256)] {
          let n = (rows * stride).to_int64()
          let a = g.allocate(n)
          planes.push(a)
          view[k] = region(a, 0L, n)
        }
      }
      // Compact allocations were created in layer-major order. Match
      // the archive plane order (all values first, then all index keys).
      g.batch.compact[lane] = Array::makei(8, i => planes[2 * (i % 4) + i / 4])
      g.lanes.push(view)
      continue
    }
    let arena = g.buffers["cache20"]
    let mut off = CAPACITY * 1024 - lane * SIDE_BYTES
    fn ring(key : String, bytes : Int32) -> Unit raise {
      view[key] = region(arena, off.to_int64(), bytes.to_int64())
      off += bytes
    }
    for i in 0..<40 {
      ring("window\{i}", RING_BYTES)
    }
    for m in 0..<3 {
      ring("mtp_ring\{m}", RING_BYTES)
    }
    for l in [2, 8, 14, 20] {
      ring("carry\{l}", CARRY_BYTES)
      let rows = if l == 20 { size } else { size / 2 }
      for (key, stride) in [("cache\{l}", 1024), ("keys\{l}", 256)] {
        let len = rows * stride
        view[key] = region(
          g.buffers[key],
          (lane * len).to_int64(),
          len.to_int64(),
        )
      }
    }
    g.lanes.push(view)
  }
  if paged {
    let planes = []
    for (stem, stride) in [("cache", 1024), ("keys", 256)] {
      for l in [2, 8, 14, 20] {
        planes.push(
          (g.buffers["\{stem}\{l}"], if l == 20 { stride } else { stride / 2 }),
        )
      }
    }
    let pool = @tier.Pool::new(g.ctx, planes, sides)
    g.tier = Some(pool)
    if g.tp == 0 {
      // Per-rank retained NVMe budget. No allocation at startup and no
      // relationship to the number of simultaneous generation lanes.
      let mib = @string.parse_int(
        @env.get_env_var("LUNAFLUX_PREFIX_CACHE_MIB").unwrap_or("32768"),
      )
      guard mib > 0 else { fail("Invalid LUNAFLUX_PREFIX_CACHE_MIB") }
      g.book = Some(
        @lease.Book::new(mib, PREFIX_TTL_MS, weight=rows => {
          pool.checkpoint_mib(rows)
        }),
      )
    }
  }
}

///|
/// All launches in one proposal/verification step own the same peer link.
/// Yield to the HTTP event loop only between steps, never midway through
/// a peer exchange. Both ranks switch the private views together.
async fn GPU::enter(g : GPU, lane : Int32) -> Unit {
  if g.lanes.length() > 1 {
    let tick = g.ingress.take_tick_ms()
    if tick > 0 {
      @async.sleep(tick)
    } else if g.share.active > 1 {
      @async.sleep(0)
    }
  }
  g.step.acquire()
  g.lane = lane
}

///|
fn lane_word(word : Int32, lane : Int32) -> Int32 {
  word | (lane << 18)
}

///|
fn read_lane(word : Int32, width : Int32) -> Int32 raise {
  let lane = word >> 18
  guard lane >= 0 && lane < width else { fail("Invalid TP lane") }
  lane
}
