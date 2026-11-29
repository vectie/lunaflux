///|
/// Pure numeric placement of the routed-output round, independent of device.
#derive(Debug, Eq)
pub(all) enum MoeCombineRounding {
  SumThenBf16
  Bf16RoutedThenSum
}

///|
pub extend MoeCombineRounding with Eq::{equal, not_equal}

///|
pub extend MoeCombineRounding with @debug.Debug::{to_repr}

///|
/// Two F32 inputs and one BF16 publication. Reduction placement is separate:
/// global routed + replicated shared, or rank-local routed + sharded shared.
/// Callers must not reduce a replicated shared contribution more than once.
pub struct MoeCombinePrecision {
  priv maximum_rows : Int32
  priv hidden : Int32
  priv rounding : MoeCombineRounding
  priv input_bytes : Int64
  priv output_bytes : Int64
}

///|
pub fn MoeCombinePrecision::new(
  maximum_rows~ : Int32,
  hidden~ : Int32,
  rounding~ : MoeCombineRounding,
  memory_ceiling~ : Int64,
) -> Self raise PrecisionPlanError {
  guard maximum_rows > 0 && hidden > 0 else { raise IllegalPlacement }
  let cells = expert_checked_mul(maximum_rows.to_int64(), hidden.to_int64())
  let input_bytes = expert_checked_mul(cells, 4L)
  let output_bytes = expert_checked_mul(cells, 2L)
  let total = expert_checked_mul(cells, 10L)
  guard total <= memory_ceiling else { raise MemoryBudgetExceeded }
  { maximum_rows, hidden, rounding, input_bytes, output_bytes, }
}

///|
pub fn MoeCombinePrecision::geometry(self : Self) -> (Int32, Int32) {
  (self.maximum_rows, self.hidden)
}

///|
pub fn MoeCombinePrecision::rounding(self : Self) -> MoeCombineRounding {
  self.rounding
}

///|
pub fn MoeCombinePrecision::buffer_bytes(self : Self) -> (Int64, Int64) {
  (self.input_bytes, self.output_bytes)
}
