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
  let plan = { cone, width: if cone { width } else { CHUNK }, heads, fp8, }
  if tp {
    println(
      "prefill cone=\{cone} width=\{plan.width} heads=\{heads} fp8=\{fp8}",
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
