///|
/// Preparation-time instruction-fetch costs, including actual boundary HALTs.
/// Describes an optional hardware schedule; it does not admit that capability.
#derive(Eq)
pub struct DescriptorFetchPlan {
  non_halt_descriptors : Int64
  halt_descriptors : Int64
  scalar_fetch_edges : Int64
  four_word_fetch_edges : Int64
}

///|
fn DescriptorFetchPlan::new(nonhalt : Int64, halts : Int64) -> Self {
  {
    non_halt_descriptors: nonhalt,
    halt_descriptors: halts,
    scalar_fetch_edges: (nonhalt + halts) * 48L,
    four_word_fetch_edges: (nonhalt + halts) * 13L,
  }
}

///|
/// Constant-time access to the retained preparation result. No token-time scan.
pub fn PreparedProgram::descriptor_fetch_plan(
  self : Self,
) -> DescriptorFetchPlan {
  self.fetch_plan
}

///|
pub fn DescriptorFetchPlan::to_json(self : Self) -> Json {
  {
    "non_halt_descriptors": self.non_halt_descriptors,
    "halt_descriptors": self.halt_descriptors,
    "scalar_fetch_edges": self.scalar_fetch_edges,
    "four_word_fetch_edges": self.four_word_fetch_edges,
    "scope": "Prepared chunk fetch only: 48 edges per scalar descriptor or 13 with four banks and one final settle edge. Includes boundary HALTs after concatenation; excludes decode, execution, DDR loading and host time. Not hardware admission or measured latency.",
  }
}
