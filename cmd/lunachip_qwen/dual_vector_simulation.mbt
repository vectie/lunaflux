///|
/// Qualification only: alternates accepted and intentionally wrong proposals.
/// Proposal construction uses target answers solely to force both branches;
/// these are never draft-acceptance or performance samples.
async fn simulate_dual_vector(
  source : Source,
  device : @device.DeviceContract,
  plans : Array[@qwen.DecodeStep],
  prompt : Array[Int32],
  generation : Int32,
  output : String,
  shared_load~ : Bool = false,
  gemv_rows2~ : Bool = false,
) -> Unit {
  let mut serial = Emulator::new(source)
  let paired = Emulator::new(source, dual_vector=true)
  let history = prompt.copy()
  let weights = plans[0].adaptive_weight_plan().unwrap()
  fn execute(
    machine : Emulator,
    plan : @qwen.DecodeStep,
    token : Int32,
  ) -> Bytes raise {
    machine.write(plan.embedding_address(), source.step_input(plan, token))
    machine.write(plan.constants_address(), plan.constants())
    for i in 0..<plan.program_count() {
      machine.execute(plan.program(i).unwrap())
    }
    float_bytes(
      Array::makei(151936, i => {
        machine.read(plan.logits_address() + i.to_uint64() * 4UL)
      })[:],
    )
  }
  fn argmax(logits : Bytes) -> Int32 raise {
    greedy(
      Array::makei(151936, i => {
        Float::reinterpret_from_uint(decode_word(logits, i))
      })[:],
    )
  }
  for position in 0..<(prompt.length() - 1) {
    let expected = execute(serial, plans[position], prompt[position])
    assert_eq(execute(paired, plans[position], prompt[position]), expected)
  }
  let records : Array[Json] = []
  let mut generated = 0
  let mut round = 0
  while generated < generation {
    let position = history.length() - 1
    let seed = history[position]
    let golden0 = execute(serial, plans[position], seed)
    let target0 = argmax(golden0)
    if generation - generated == 1 || terminal_token(target0) {
      assert_eq(
        execute(paired, plans[position], seed),
        golden0,
        msg="single fallback after a speculative window",
      )
      history.push(target0)
      generated += 1
      records.push({
        "position": position,
        "single": true,
        "exact_logit_words": 151936,
      })
      break
    }
    let draft = if round % 2 == 0 { (target0 + 1) % 151936 } else { target0 }
    let plan = @qwen.prepare_dual_vector_decode(
      device,
      source.layout,
      position,
      weights,
      shared_load~,
      gemv_rows2~,
    )
    let branch = Emulator::new(source)
    for (address, value) in serial.ram {
      branch.ram[address] = value
    }
    let golden1 = execute(branch, plan.second(), draft)
    for (step, token) in [(plan.first(), seed), (plan.second(), draft)] {
      paired.write(step.embedding_address(), source.step_input(step, token))
      paired.write(step.constants_address(), step.constants())
    }
    paired.execute(plan.program())
    for
      (lane, step, golden) in [
        (0, plan.first(), golden0),
        (1, plan.second(), golden1),
      ] {
      let actual = float_bytes(
        Array::makei(151936, i => {
          paired.read(step.logits_address() + i.to_uint64() * 4UL)
        })[:],
      )
      assert_eq(
        actual,
        golden,
        msg="pair/serial full logits lane=\{lane} round=\{round}",
      )
      @fs.write_file(
        output + "/pair\{round}-lane\{lane}-logits.bin",
        actual,
        create_mode=CreateNew,
      )
    }
    history.push(target0)
    generated += 1
    if draft == target0 {
      let target1 = argmax(golden1)
      history.push(target1)
      generated += 1
      serial = branch
    }
    records.push({
      "position": position,
      "seed": seed,
      "draft": draft,
      "target": target0,
      "accepted": draft == target0,
      "committed_kv_end": position + (if draft == target0 { 2 } else { 1 }),
      "exact_logit_words": 303872,
      "forced_branch": true,
    })
    @fs.write_file(
      output + "/paired-progress.json",
      Json(records.copy()).stringify(indent=2) + "\n",
    )
    round += 1
    if terminal_token(history.last().unwrap()) {
      break
    }
  }
  @fs.write_file(
    output + "/paired-result.json",
    (
      {
        "status": "PASS",
        "physical_execution": false,
        "measured_acceptance": false,
        "scope": "Full ordered target logits for both lanes, forced acceptance/rejection, append-only future KV discarded by frontier and overwritten on continuation; no performance claim.",
        "tokens": history,
        "records": records,
      } : Json).stringify(indent=2) +
    "\n",
    create_mode=CreateNew,
  )
  println("DUAL_VECTOR_FULL_TARGET_LOGITS_AND_REJECTION_CONTINUATION_PASS")
}
