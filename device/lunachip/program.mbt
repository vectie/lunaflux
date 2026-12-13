///|
/// Startup-prepared chunks. Each chunk ends with HALT and retains scratch
/// ownership until the entire program completes.
pub struct PreparedProgram {
  priv chunks : ReadOnlyArray[Bytes]
  priv vector_plan : VectorIssuePlan
  priv row_write_plan : MatrixRowWritePlan
  priv store_plan : StorePassPlan
  priv fetch_plan : DescriptorFetchPlan
  priv descriptor_prefetches : Int32
}

///|
pub fn PreparedProgram::new(
  operations : ArrayView[Instruction],
) -> Self raise AdapterError {
  if operations.is_empty() || operations.length() > 1048576 {
    raise InvalidProgram
  }
  for op in operations {
    if op.words[0] == 0U {
      raise InvalidProgram
    }
  }
  let chunks : Array[Bytes] = []
  let store_plan = operations
    .iter()
    .fold(init=StorePassPlan::empty(), (plan, op) => {
      plan.plus(op.store_pass_plan())
    })
  let row_write_plan = operations
    .iter()
    .fold(init=MatrixRowWritePlan::empty(), (plan, op) => {
      plan.plus(op.matrix_row_write_plan())
    })
  let vector_plan = operations
    .iter()
    .fold(init=VectorIssuePlan::empty(), (plan, op) => {
      plan.plus(op.vector_issue_plan())
    })
  let mut start = 0
  while start < operations.length() {
    let count = (operations.length() - start).min(2047)
    let bytes = Array::make((count + 1) * 64, b'\x00')
    for i in 0..<count {
      for j, word in operations[start + i].words {
        for k in 0..<4 {
          bytes[i * 64 + j * 4 + k] = (word >> (k * 8)).to_byte()
        }
      }
    }
    // The all-zero last instruction is the canonical HALT.
    chunks.push(Bytes::from_array(bytes[:]))
    start += count
  }
  {
    descriptor_prefetches: 0,
    fetch_plan: DescriptorFetchPlan::new(
      operations.length().to_int64(),
      chunks.length().to_int64(),
    ),
    chunks: ReadOnlyArray::from_array(chunks),
    vector_plan,
    row_write_plan,
    store_plan,
  }
}

///|
pub fn PreparedProgram::chunk_count(self : Self) -> Int32 {
  self.chunks.length()
}

///|
pub fn PreparedProgram::chunk(self : Self, index : Int32) -> Bytes? {
  self.chunks.get(index)
}

///|
/// Consecutive programs share scratch and execute straight-line instructions.
/// Replace their boundary HALTs with one HALT per hardware instruction window.
pub fn PreparedProgram::concatenate(
  programs : ArrayView[PreparedProgram],
) -> Self raise AdapterError {
  if programs.is_empty() {
    raise InvalidProgram
  }
  if programs.iter().any(p => p.descriptor_prefetches != 0) {
    raise InvalidProgram
  }
  let result : Array[Bytes] = []
  let store_plan = programs
    .iter()
    .fold(init=StorePassPlan::empty(), (plan, program) => {
      plan.plus(program.store_plan)
    })
  let row_write_plan = programs
    .iter()
    .fold(init=MatrixRowWritePlan::empty(), (plan, program) => {
      plan.plus(program.row_write_plan)
    })
  let vector_plan = programs
    .iter()
    .fold(init=VectorIssuePlan::empty(), (plan, program) => {
      plan.plus(program.vector_plan)
    })
  let buf = @buffer.Buffer(capacity=131072)
  let halt = Bytes::make(64, b'\x00')
  for program in programs {
    for chunk in program.chunks {
      let end = chunk.length() - 64
      let mut offset = 0
      while offset < end {
        let n = (end - offset).min(2047 * 64 - buf.length())
        buf.write_bytesview(chunk[offset:offset + n])
        offset += n
        if buf.length() == 2047 * 64 {
          buf.write_bytesview(halt[:])
          result.push(buf.to_bytes())
          buf.reset()
        }
      }
    }
  }
  if !buf.is_empty() {
    buf.write_bytesview(halt[:])
    result.push(buf.to_bytes())
  }
  {
    descriptor_prefetches: 0,
    fetch_plan: DescriptorFetchPlan::new(
      programs
      .iter()
      .fold(init=0L, (count, p) => count + p.fetch_plan.non_halt_descriptors),
      result.length().to_int64(),
    ),
    chunks: ReadOnlyArray::from_array(result),
    vector_plan,
    row_write_plan,
    store_plan,
  }
}
