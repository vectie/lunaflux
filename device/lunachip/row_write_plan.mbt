///|
/// Preparation-time E142 matrix write costs. This describes optional hardware
/// eligibility, not capability admission, measured latency or arithmetic work.
#derive(Eq)
pub struct MatrixRowWritePlan {
  scalar_write_cycles : Int64
  row4_write_cycles : Int64
  row4_rows : Int64
  row4_descriptors : Int64
}

///|
fn MatrixRowWritePlan::empty() -> Self {
  {
    scalar_write_cycles: 0L,
    row4_write_cycles: 0L,
    row4_rows: 0L,
    row4_descriptors: 0L,
  }
}

///|
fn MatrixRowWritePlan::plus(self : Self, other : Self) -> Self {
  {
    scalar_write_cycles: self.scalar_write_cycles + other.scalar_write_cycles,
    row4_write_cycles: self.row4_write_cycles + other.row4_write_cycles,
    row4_rows: self.row4_rows + other.row4_rows,
    row4_descriptors: self.row4_descriptors + other.row4_descriptors,
  }
}

///|
fn Instruction::matrix_row_write_plan(self : Self) -> MatrixRowWritePlan {
  let w = self.words
  if w[0] != 4U ||
    (
      w[10] != 4U &&
      w[10] != 5U &&
      w[10] != 6U &&
      w[10] != 7U &&
      w[10] != 8U &&
      w[10] != 9U &&
      w[10] != 10U
    ) {
    return MatrixRowWritePlan::empty()
  }
  let rows = w[4].to_int64() *
    (if w[10] == 10U { 3L } else if w[10] == 9U { 2L } else { 1L })
  let eligible = w[1] % 4U == 0U && w[4] % 64U == 0U
  {
    scalar_write_cycles: rows,
    row4_write_cycles: if eligible {
      rows / 4L
    } else {
      rows
    },
    row4_rows: if eligible {
      rows
    } else {
      0L
    },
    row4_descriptors: if eligible {
      1L
    } else {
      0L
    },
  }
}

///|
/// Retained at preparation; no token-time descriptor scan or allocation.
pub fn PreparedProgram::matrix_row_write_plan(
  self : Self,
) -> MatrixRowWritePlan {
  self.row_write_plan
}

///|
pub fn MatrixRowWritePlan::to_json(self : Self) -> Json {
  {
    "scalar_write_cycles": self.scalar_write_cycles,
    "row4_write_cycles": self.row4_write_cycles,
    "row4_rows": self.row4_rows,
    "row4_descriptors": self.row4_descriptors,
    "scope": "Preparation-time E142 matrix write edges with aligned four-row retirement or scalar fallback. Excludes selector priming, arithmetic, DDR, prefetch handoff and host time. Not hardware admission or measured speed.",
  }
}
