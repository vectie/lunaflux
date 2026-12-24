///|
/// Both the histogram and the projections must use the same member count
/// encoding. Paired lanes and decode retain their existing kernels.
fn PrefillPlan::expert_tile(
  self : PrefillPlan,
  rows : Int32,
  paired : Bool,
) -> Int32 {
  if self.wide_experts && self.pack && self.fp8 && !paired && rows >= KEEP {
    64
  } else {
    32
  }
}

///|
fn expert_group_symbol(rows : Int32, tile : Int32) -> String {
  if rows <= 6 {
    "select6_jobs"
  } else if tile == 64 {
    "group_experts_prefill64"
  } else {
    "group_experts_prefill"
  }
}

///|
fn expert_project_symbol(tile : Int32, bits : Int32) -> String {
  if tile == 64 {
    "mat_moe_prefill64_u8_hb\{bits}"
  } else {
    "mat_moe_prefill_u8_hb\{bits}"
  }
}

///|
/// One block selects and groups all decode rows. The draft graph has
/// a different router and still uses the independent grouping kernel.
fn GPU::route_experts(g : GPU, f : String, tile : Int32) -> Unit raise {
  let args = [
    "router",
    f + "gate.bias",
    "ids",
    "prob",
    f + "gate.bias_vl",
    "token",
  ]
  let group = expert_group_symbol(g.rows, tile)
  if g.tp >= 0 && g.rows <= 6 {
    args.push("u_eid")
    args.push("u_count")
    args.push("u_slots")
    g.run(group, 1, args, reuse=g.rows)
  } else {
    g.run("select6", 1, args)
    if g.tp >= 0 {
      g.run(
        group,
        1,
        ["ids", "u_eid", "u_count", "u_slots", "token"],
        reuse=g.rows,
      )
    }
  }
}
