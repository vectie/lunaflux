///|
fn context_instruction(op : Instruction, context : UInt32) -> Instruction {
  let words = op.words[:].to_owned()
  words[15] = context
  { words: ReadOnlyArray::from_array(words), }
}

///|
fn memory_ranges_overlap(a : Instruction, b : Instruction) -> Bool {
  let x = a.words[8].to_uint64()
  let y = b.words[8].to_uint64()
  x < y + b.words[4].to_uint64() * 4UL && y < x + a.words[4].to_uint64() * 4UL
}

///|
fn shareable_load(op : Instruction) -> Bool {
  op.words[0] == 14U && op.words[10] == 0U && op.words[1] != 0U
}

///|
// Only prepared context-local instruction streams enter this compiler pass.
// Moving the right STORE prelude before the left read-only suffix must not
// change any left read. Indirect pointers make this proof unavailable.
// With no STORE remaining, equal-address LOADs observe the same DDR version.
fn append_context_prefix(
  output : Array[Instruction],
  left : ArrayView[Instruction],
  right : ArrayView[Instruction],
  shared_load~ : Bool,
) -> Unit {
  let mut a = 0
  let mut b = 0
  for i, op in left {
    if op.words[0] == 15U {
      a = i + 1
    }
  }
  for i, op in right {
    if op.words[0] == 15U {
      b = i + 1
    }
  }
  let safe = shared_load &&
    left[a:]
    .iter()
    .all(op => {
      op.words[0] != 14U ||
      (
        op.words[10] == 0U &&
        right[:b]
        .iter()
        .all(w => w.words[0] != 15U || !memory_ranges_overlap(op, w))
      )
    })
  if !safe {
    for op in left {
      output.push(op)
    }
    for op in right {
      output.push(context_instruction(op, 1U))
    }
    return
  }
  for op in left[:a] {
    output.push(op)
  }
  for op in right[:b] {
    output.push(context_instruction(op, 1U))
  }
  for op in left[a:] {
    let mut matched = -1
    if shareable_load(op) {
      for j in b..<right.length() {
        if shareable_load(right[j]) && op.words == right[j].words {
          matched = j
          break
        }
      }
    }
    if matched < 0 {
      output.push(op)
    } else {
      for other in right[b:matched] {
        output.push(context_instruction(other, 1U))
      }
      let words = op.words[:].to_owned()
      words[10] = 3U
      output.push({ words: ReadOnlyArray::from_array(words), })
      b = matched + 1
    }
  }
  for op in right[b:] {
    output.push(context_instruction(op, 1U))
  }
}
