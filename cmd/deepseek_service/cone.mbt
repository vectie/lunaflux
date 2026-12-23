///|
/// Keep every causal predecessor of the 127 live local rows at a seal.
/// The global keys for all positions are still produced at layer 20.
/// Round up to complete physical strips so the suffix follows the full
/// plan's reduction order, including MTP and a possible tiny head tail.
const CONE_ROWS : Int32 = (20 + 1) * (128 - 1)

///|
const CONE_FLAG : Int32 = 0x8000

///|
const SPILL_FLAG : Int32 = 0x2000

///|
const AHEAD_FLAG : Int32 = 0x4000

///|
priv struct PrefillPlan {
  cone : Bool
  width : Int32
  heads : Int32
  fp8 : Bool
  pack : Bool
  fused_reduce : Bool
  wide_experts : Bool
  resident_attention : Bool
  dense_tiles : Bool
  replay : Bool
}

///|
/// The packed field on LFV8 was a boolean. Code 2 changes the number of
/// rendezvous, so both ranks must agree before publishing any payload.
fn PrefillPlan::pack_code(self : PrefillPlan) -> Int32 {
  if self.dense_tiles {
    5
  } else if self.resident_attention {
    4
  } else if self.wide_experts {
    3
  } else if self.fused_reduce {
    2
  } else if self.pack {
    1
  } else {
    0
  }
}

///|
fn prefill_plan(tp : Bool) -> PrefillPlan raise {
  let width = @string.parse_int(
    @env.get_env_var("LUNAFLUX_PREFILL_ROWS").unwrap_or("512"),
  )
  guard width == CHUNK || width == 2048 || width == 4096 else {
    fail("Invalid prefill width")
  }
  let cone = tp && @env.get_env_var("LUNAFLUX_CED") != Some("0")
  let heads = if tp && @env.get_env_var("LUNAFLUX_PREFILL_HEADS") != Some("2") {
    4
  } else {
    2
  }
  let fp8 = tp && @env.get_env_var("LUNAFLUX_PREFILL_FP8") == Some("1")
  let mode = @env.get_env_var("LUNAFLUX_PREFILL_PACK")
  let wide_experts = fp8 && mode == Some("wide")
  let resident_attention = fp8 && mode == Some("resident")
  let dense_tiles = fp8 && mode == Some("dense")
  let fused_reduce = wide_experts ||
    resident_attention ||
    dense_tiles ||
    (fp8 && mode == Some("reduce"))
  let pack = fused_reduce || (fp8 && mode == Some("1"))
  let replay = cone && @env.get_env_var("LUNAFLUX_CED") == Some("replay")
  let plan = {
    cone,
    width: if cone {
      width
    } else {
      CHUNK
    },
    heads,
    fp8,
    pack,
    fused_reduce,
    wide_experts,
    resident_attention,
    dense_tiles,
    replay,
  }
  if tp {
    println(
      "prefill cone=\{cone} width=\{plan.width} heads=\{heads} fp8=\{fp8} packed=\{pack} replay=\{replay} fused_reduce=\{fused_reduce} wide_experts=\{wide_experts} resident_attention=\{resident_attention} dense_tiles=\{dense_tiles}",
    )
  }
  plan
}

///|
fn PrefillPlan::strip(
  self : PrefillPlan,
  pos : Int32,
  end : Int32,
  seal : Int32,
  contested : Bool,
) -> (Int32, Int32) {
  let boundary = if seal > 0 { seal } else { end - 1 }
  let left = end - pos
  if !self.cone || left <= CHUNK || pos % CHUNK != 0 {
    return (prefill_rows(left, true), 40)
  }
  if !contested &&
    self.width > CHUNK &&
    boundary - pos >= CONE_ROWS + self.width {
    return (self.width, 20)
  }
  // A strip can omit the last four layers once the next strip starts
  // at least (4 + 1) * 127 rows before the seal. The extra window keeps
  // all three MTP rings live. Bound graph variants to five cut points.
  let gap = boundary - pos - CHUNK
  let skipped = ((gap / 127 - 1).max(0) / 4 * 4).min(20)
  (CHUNK, 40 - skipped)
}

///|
/// Start Engram page reads for the next strip after both ranks have
/// launched this graph. The lookup consumes at most three preceding IDs.
fn Tables::lookahead(
  t : Tables,
  history : Array[Int32],
  next : Array[Int32],
) -> Unit raise {
  if next.is_empty() {
    return
  }
  let tail = Array::makei(history.length().min(3), i => {
    history[history.length() - history.length().min(3) + i]
  })
  for id in next {
    tail.push(id)
    if id != VISUAL_ROW {
      ignore(t.prefetch(tail))
    }
  }
}

///|
/// LFV8 reserves two cut codes below the actual layer-20 boundary.
/// They never represent real backbone depths.
const REPLAY_BODY : Int32 = 18

///|
const REPLAY_END : Int32 = 19

///|
const KEEP : Int32 = 127

///|
/// Leave a final encoder strip with two disjoint ranges of KEEP rows,
/// so that the decoder can compact the tail in-place without a stash.
/// Only the head may start at an odd position (ratio-two carry).
fn PrefillPlan::replay_strip(
  self : PrefillPlan,
  left : Int32,
  busy : Bool,
) -> (Int32, Int32) {
  let pending = left - 1
  if pending < KEEP * 2 {
    return (left, 40)
  }
  if pending <= self.width && (!busy || pending <= CHUNK) {
    return (pending, REPLAY_END)
  }
  if !busy && pending >= self.width + 2 * KEEP {
    return (self.width, REPLAY_BODY)
  }
  (
    (pending - 2 * KEEP).min(if busy { CHUNK } else { self.width }) / 2 * 2,
    REPLAY_BODY,
  )
}

///|
fn PrefillPlan::valid_cut(
  self : PrefillPlan,
  pos : Int32,
  n : Int32,
  depth : Int32,
) -> Bool {
  if !self.cone || pos < 0 || n <= 0 || pos > CAPACITY - n {
    return false
  }
  if depth == REPLAY_BODY || depth == REPLAY_END {
    return self.replay &&
      pos % 2 == 0 &&
      n >= KEEP * 2 &&
      (if depth == REPLAY_END {
        n <= self.width
      } else {
        n % 2 == 0 && n <= self.width
      })
  }
  pos % CHUNK == 0 && (n == CHUNK || (depth == 20 && n == self.width))
}

///|
/// Replay controls are wire codes, never layer numbers. Only an ordinary
/// cone boundary may terminate the backbone before its decoder tail.
fn cone_stop(layer : Int32, cut : Int32) -> Bool {
  cut >= 20 && layer == cut
}

///|
/// Only the compacted suffix has a local origin. Encoder strips still
/// address the ordinary ring (or the wide linear window) on every row.
fn replay_decoder(layer : Int32, cut : Int32) -> Bool {
  cut == REPLAY_END && layer >= 20
}
