///|
/// Preparation-time issue costs for independent elementwise descriptors.
/// These count eligible issue edges, not latency or a hardware capability.
/// Ordered reductions and fused SWG1 are deliberately excluded.
#derive(Eq)
pub struct VectorIssuePlan {
  scalar_issue_cycles : Int64
  vector4_issue_cycles : Int64
  vector4_elements : Int64
  vector4_descriptors : Int64
}

///|
fn VectorIssuePlan::empty() -> Self {
  {
    scalar_issue_cycles: 0L,
    vector4_issue_cycles: 0L,
    vector4_elements: 0L,
    vector4_descriptors: 0L,
  }
}

///|
fn VectorIssuePlan::plus(self : Self, other : Self) -> Self {
  {
    scalar_issue_cycles: self.scalar_issue_cycles + other.scalar_issue_cycles,
    vector4_issue_cycles: self.vector4_issue_cycles + other.vector4_issue_cycles,
    vector4_elements: self.vector4_elements + other.vector4_elements,
    vector4_descriptors: self.vector4_descriptors + other.vector4_descriptors,
  }
}

///|
fn Instruction::vector_issue_plan(self : Self) -> VectorIssuePlan {
  let w = self.words
  let (op, dst, a, b, n, flags) = (w[0], w[1], w[2], w[3], w[4], w[10])
  let unary = op == 1U || op == 12U
  let binary = op == 2U || op == 3U || op == 13U
  fn safe(source : UInt32) -> Bool {
    source == dst || source + n <= dst || dst + n <= source
  }
  let b_safe = unary ||
    flags == 2U ||
    (if flags == 1U { b < dst || dst + n <= b } else { safe(b) })
  if !(unary || binary) ||
    (op == 13U && flags == 1U) ||
    n < 4U ||
    !safe(a) ||
    !b_safe {
    return VectorIssuePlan::empty()
  }
  let aligned = (a | dst | n) % 4U == 0U &&
    (unary || flags != 0U || b % 4U == 0U)
  let count = n.to_int64()
  {
    scalar_issue_cycles: count,
    vector4_issue_cycles: if aligned {
      count / 4L
    } else {
      count
    },
    vector4_elements: if aligned {
      count
    } else {
      0L
    },
    vector4_descriptors: if aligned {
      1L
    } else {
      0L
    },
  }
}

///|
/// Retained during preparation; querying never re-parses a descriptor stream.
pub fn PreparedProgram::vector_issue_plan(self : Self) -> VectorIssuePlan {
  self.vector_plan
}

///|
pub fn VectorIssuePlan::to_json(self : Self) -> Json {
  {
    "scalar_issue_cycles": self.scalar_issue_cycles,
    "vector4_issue_cycles": self.vector4_issue_cycles,
    "vector4_elements": self.vector4_elements,
    "vector4_descriptors": self.vector4_descriptors,
    "scope": "Preparation-time eligible independent vector issue costs. Excludes ordered reductions, SWG1, drain/control, DDR and host time. Not proof of hardware capability or measured speed.",
  }
}
