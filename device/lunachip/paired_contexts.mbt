///|
// Decode only an already prepared, validated program. This is not an admission
// API for arbitrary caller-supplied instruction bytes.
fn prepared_instructions(
  program : PreparedProgram,
) -> Array[Instruction] raise AdapterError {
  if program.descriptor_prefetches != 0 {
    raise InvalidProgram
  }
  let operations : Array[Instruction] = []
  for bytes in program.chunks {
    for pc in 0..<(bytes.length() / 64 - 1) {
      let words = Array::makei(16, field => {
        let at = pc * 64 + field * 4
        bytes[at].to_uint() |
        (bytes[at + 1].to_uint() << 8) |
        (bytes[at + 2].to_uint() << 16) |
        (bytes[at + 3].to_uint() << 24)
      })
      if words[0] == 0U || words[11:].iter().any(x => x != 0U) {
        raise InvalidProgram
      }
      operations.push({ words: ReadOnlyArray::from_array(words), })
    }
  }
  operations
}

///|
/// Experimental DUV1 assembly, not live hardware admission. Both inputs must
/// be adaptive row512 programs without DPF1 hints. Each non-matrix prefix of
/// context 0 runs before the corresponding prefix of context 1. Equal GEMVs
/// consume one shared weight stream and retain separate arithmetic state.
/// The model adapter must establish causal DDR dependencies and disjoint
/// embedding/logit storage; an arbitrary pair of programs need not be causal.
/// The caller must check DUV1 and its layout identity before device execution.
pub fn PreparedProgram::pair_contexts(
  first : PreparedProgram,
  second : PreparedProgram,
  shared_load~ : Bool = false,
  gemv_rows2~ : Bool = false,
) -> PreparedProgram raise AdapterError {
  let left = prepared_instructions(first)
  let right = prepared_instructions(second)
  let output : Array[Instruction] = []
  let mut a = 0
  let mut b = 0
  let mut shared = 0
  while a < left.length() || b < right.length() {
    let a0 = a
    let b0 = b
    while a < left.length() && left[a].words[0] != 4U {
      a += 1
    }
    while b < right.length() && right[b].words[0] != 4U {
      b += 1
    }
    append_context_prefix(output, left[a0:a], right[b0:b], shared_load~)
    if a == left.length() && b == right.length() {
      break
    }
    if a == left.length() ||
      b == right.length() ||
      left[a].words != right[b].words {
      raise InvalidProgram
    }
    let words = left[a].words[:].to_owned()
    if words[10] != 8U || words[4] > 512U || words[4] % 64U != 0U {
      raise InvalidProgram
    }
    words[10] = 9U
    output.push({ words: ReadOnlyArray::from_array(words), })
    shared += 1
    a += 1
    b += 1
  }
  if shared == 0 {
    raise InvalidProgram
  }
  PreparedProgram::new(
    (if gemv_rows2 { output.map(paired_scratch_gemv) } else { output })[:],
  )
}
