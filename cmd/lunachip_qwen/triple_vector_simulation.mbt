///|
// Force both rejection levels and acceptance so discarded logits are checked
// too. This is a numerical oracle, never a timed or measured draft sample.
async fn simulate_triple_vector(
  source : Source,
  device : @device.DeviceContract,
  plans : Array[@qwen.DecodeStep],
  prompt : Array[Int32],
  generation : Int32,
  output : String,
  logits_overlap : Bool,
) -> Unit {
  let serial = Emulator::new(source)
  let candidate = Emulator::new(source, triple_vector=true)
  let frontier = @qwen.SpeculativeFrontier::new(
    prompt[:],
    generation,
    plans.length(),
  )
  guard plans[0].adaptive_weight_plan() is Some(weights) &&
    plans[0].uses_fused_swiglu() else {
    fail("TV31 requires an explicit fused S512 plan")
  }
  fn logits(e : Emulator, plan : @qwen.DecodeStep) -> Bytes raise {
    float_bytes(
      Array::makei(151936, i => {
        e.read(plan.logits_address() + i.to_uint64() * 4UL)
      })[:],
    )
  }
  fn input(e : Emulator, step : @qwen.DecodeStep, token : Int32) -> Unit raise {
    e.write(step.embedding_address(), source.step_input(step, token))
    e.write(step.constants_address(), step.constants())
  }
  fn execute(
    e : Emulator,
    plan : @qwen.DecodeStep,
    token : Int32,
  ) -> Bytes raise {
    input(e, plan, token)
    e.execute(plan.program(0).unwrap())
    logits(e, plan)
  }
  for i in 0..<(prompt.length() - 1) {
    assert_eq(
      execute(candidate, plans[i], prompt[i]),
      execute(serial, plans[i], prompt[i]),
    )
  }
  let records : Array[Json] = []
  let mut checked = 0
  while !frontier.done() {
    let p = frontier.position()
    let width = frontier.remaining().min(3)
    let round = records.length()
    let stream = if width == 3 {
      let t = @qwen.prepare_triple_vector_decode(
        device,
        source.layout,
        p,
        weights,
        logits_overlap~,
      )
      (Array::makei(3, i => t.step(i).unwrap()), t.program())
    } else if width == 2 {
      let t = @qwen.prepare_dual_vector_decode(
        device,
        source.layout,
        p,
        weights,
        shared_load=true,
        gemv_rows2=true,
      )
      ([t.first(), t.second()], t.program())
    } else {
      ([plans[p]], plans[p].program(0).unwrap())
    }
    let (steps, program) = stream
    let targets : Array[Int32] = []
    let golden : Array[Bytes] = []
    let inputs = [frontier.seed()]
    let mut oracle = serial
    let mut cut = width
    for lane in 0..<width {
      let step = steps[lane]
      assert_eq(
        step.embedding_address(),
        plans[p].embedding_address() + lane.to_uint64() * 4096UL,
      )
      assert_eq(step.logits_address(), plans[p + lane].logits_address())
      assert_eq(step.constants_address(), plans[p + lane].constants_address())
      input(candidate, step, inputs[lane])
      // Compare against the original single-position program, including
      // its original workspace base. Keep rejected KV out of the oracle.
      let bytes = execute(oracle, plans[p + lane], inputs[lane])
      golden.push(bytes)
      let id = greedy(
        Array::makei(151936, i => {
          Float::reinterpret_from_uint(decode_word(bytes, i))
        })[:],
      )
      targets.push(id)
      if lane + 1 < width {
        let wrong = width == 3 && round % 3 == lane
        inputs.push(if wrong { (id + 1) % 151936 } else { id })
        if cut == width && (wrong || terminal_token(id)) {
          cut = lane + 1
          oracle = Emulator::new(source)
          for (address, value) in serial.ram {
            oracle.ram[address] = value
          }
        }
      }
    }
    let epoch = if width == 3 {
      frontier.begin_triple(inputs[1], inputs[2])
    } else {
      frontier.begin(if width == 2 { Some(inputs[1]) } else { None })
    }
    let mut matrices = 0
    let mut broadcast_words = 0
    let mut load_words = 0
    for i in 0..<program.chunk_count() {
      let chunk = program.chunk(i).unwrap()
      @fs.write_file(
        output + "/window\{round}-c\{i}.bin",
        chunk,
        create_mode=CreateNew,
      )
      for j in 0..<(chunk.length() / 64) {
        let op = decode_word(chunk, 16 * j)
        let flag = decode_word(chunk, 16 * j + 10)
        if op == 4U {
          assert_eq(flag, (7 + width).reinterpret_as_uint())
          matrices += 1
        }
        if op == 14U {
          let n = decode_word(chunk, 16 * j + 4).reinterpret_as_int()
          load_words += n
          if flag == 3U || flag == 4U {
            broadcast_words += n
          }
        }
      }
    }
    assert_eq(matrices, 971)
    candidate.execute(program)
    for lane in 0..<width {
      let actual = logits(candidate, steps[lane])
      assert_eq(
        actual,
        golden[lane],
        msg="TV31 complete logits p=\{p} lane=\{lane}",
      )
      @fs.write_file(
        output + "/window\{round}-lane\{lane}-logits.bin",
        actual,
        create_mode=CreateNew,
      )
    }
    let published = if width == 3 {
      frontier.commit_triple(epoch, targets[0], targets[1], targets[2])
    } else {
      frontier.commit(
        epoch,
        targets[0],
        if width == 2 {
          Some(targets[1])
        } else {
          None
        },
      )
    }
    assert_eq(published, cut)
    assert_eq(frontier.committed_kv_end(), p + cut)
    checked += width * 151936
    records.push({
      "position": p,
      "inputs": inputs,
      "targets": targets,
      "published": published,
      "width": width,
      "program_chunks": program.chunk_count(),
      "matrices": matrices,
      "load_words": load_words,
      "broadcast_words": broadcast_words,
      "saved_load_words": broadcast_words * (width - 1),
      "exact_logit_words": width * 151936,
    })
    @fs.write_file(
      output + "/triple-progress.json",
      Json(records.copy()).stringify(indent=2) + "\n",
    )
  }
  @fs.write_file(
    output + "/triple-result.json",
    (
      {
        "status": "PASS",
        "physical_execution": false,
        "forced_branches": true,
        "exact_generated_logit_words": checked,
        "prompt_positions_checked": prompt.length() - 1,
        "tokens": frontier.tokens().to_owned(),
        "records": records,
      } : Json).stringify(indent=2) +
    "\n",
    create_mode=CreateNew,
  )
  println("TV31_FULL_TARGET_LOGITS_AND_CONTINUATION_PASS")
}
