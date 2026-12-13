///|
// Keep each local stream in order. Hoist STORE preludes only when every
// earlier read that they cross provably sees the same DDR version.
fn triple_prefix(
  out : Array[Instruction],
  p : Array[ArrayView[Instruction]],
) -> Unit {
  let begin = Array::make(3, 0)
  for c in 0..<3 {
    for j, op in p[c] {
      if op.words[0] == 15U {
        begin[c] = j + 1
      }
    }
  }
  for c in 0..<2 {
    for read in p[c][begin[c]:] {
      if read.words[0] != 14U {
        continue
      }
      for later in (c + 1)..<3 {
        if read.words[10] != 0U ||
          p[later][:begin[later]]
          .iter()
          .any(w => w.words[0] == 15U && memory_ranges_overlap(read, w)) {
          for i in 0..<3 {
            for op in p[i] {
              out.push(context_instruction(op, i.reinterpret_as_uint()))
            }
          }
          return
        }
      }
    }
  }
  for c in 0..<3 {
    for op in p[c][:begin[c]] {
      out.push(context_instruction(op, c.reinterpret_as_uint()))
    }
  }
  fn match_load(c : Int32, load : Instruction) -> Int32 {
    for i in begin[c]..<p[c].length() {
      if p[c][i].words == load.words {
        return i
      }
    }
    -1
  }
  for op in p[0][begin[0]:] {
    if shareable_load(op) {
      let j = match_load(1, op)
      let k = match_load(2, op)
      if j >= 0 && k >= 0 {
        for (c, at) in [(1, j), (2, k)] {
          for item in p[c][begin[c]:at] {
            out.push(context_instruction(item, c.reinterpret_as_uint()))
          }
          begin[c] = at + 1
        }
        let w = op.words[:].to_owned()
        w[10] = 4U
        out.push({ words: ReadOnlyArray::from_array(w), })
        continue
      }
    }
    out.push(op)
  }
  for c in 1..<3 {
    for op in p[c][begin[c]:] {
      out.push(context_instruction(op, c.reinterpret_as_uint()))
    }
  }
}

///|
/// TV31 startup assembly for the model adapter's three causal S512 streams.
/// The caller establishes append-only KV and disjoint embedding/logit storage.
/// Each common adaptive descriptor retains its K order and one weight read.
pub fn PreparedProgram::triple_contexts(
  first : PreparedProgram,
  second : PreparedProgram,
  third : PreparedProgram,
) -> PreparedProgram raise AdapterError {
  let programs = [first, second, third].map(prepared_instructions)
  let out : Array[Instruction] = []
  let index = Array::make(3, 0)
  let mut matrices = 0
  while true {
    let prefix = Array::makei(3, c => {
      let at = index[c]
      let p = programs[c]
      while index[c] < p.length() && p[index[c]].words[0] != 4U {
        let w = p[index[c]].words
        if w[0] == 14U && w[10] != 0U {
          raise InvalidProgram
        }
        index[c] += 1
      }
      p[at:index[c]]
    })
    triple_prefix(out, prefix)
    let finished = [0, 1, 2]
      .filter(c => index[c] == programs[c].length())
      .length()
    if finished == 3 {
      break
    }
    if finished != 0 {
      raise InvalidProgram
    }
    let w = programs[0][index[0]].words
    if w[10] != 8U ||
      w[4] == 0U ||
      w[4] > 512U ||
      w[4] % 64U != 0U ||
      w != programs[1][index[1]].words ||
      w != programs[2][index[2]].words {
      raise InvalidProgram
    }
    let words = w[:].to_owned()
    words[10] = 10U
    out.push({ words: ReadOnlyArray::from_array(words), })
    matrices += 1
    for c in 0..<3 {
      index[c] += 1
    }
  }
  if matrices == 0 {
    raise InvalidProgram
  }
  PreparedProgram::new(out.map(paired_scratch_gemv)[:])
}
