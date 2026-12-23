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
    "group_experts"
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
