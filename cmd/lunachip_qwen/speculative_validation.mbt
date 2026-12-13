///|
/// Independent serial ISA execution; never runs in the measured path. A
/// rejected branch is discarded. The accepted prefix always retains its own
/// KV so every subsequent full logit row verifies rollback correctness.
async fn validate_speculative_logits(
  source : Source,
  plans : Array[@qwen.DecodeStep],
  pairs : Array[@qwen.DualVectorDecode],
  prompt : Array[Int32],
  trial : SpeculativeTrial,
  output : String,
  independent_formula~ : Bool = false,
) -> Unit {
  let mut serial = Emulator::new(source)
  let reference = if independent_formula {
    Some(Reference::new(source))
  } else {
    None
  }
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
  fn selected(bytes : Bytes) -> Int32 raise {
    greedy(
      Array::makei(151936, i => {
        Float::reinterpret_from_uint(decode_word(bytes, i))
      })[:],
    )
  }
  for p in 0..<(prompt.length() - 1) {
    assert_eq(
      @fs.read_file(output + "/prefill-p\{p}.bin").binary(),
      execute(serial, plans[p], prompt[p]),
      msg="prefill full logits",
    )
    if reference is Some(reference) {
      ignore(reference.step(prompt[p], p))
    }
  }
  let records : Array[Json] = []
  for i, sample in trial.samples {
    let golden = execute(serial, plans[sample.position], sample.seed)
    assert_eq(
      @fs.read_file(output + "/round\{i}-lane0.bin").binary(),
      golden,
      msg="lane0 full logits",
    )
    assert_eq(selected(golden), sample.target0)
    if reference is Some(reference) {
      let values = reference.step(sample.seed, sample.position)
      assert_eq(
        greedy(values[:]),
        sample.target0,
        msg="independent equation greedy",
      )
      let mut maximum = 0.0
      for j in 0..<151936 {
        maximum = maximum.max(
          (Float::reinterpret_from_uint(decode_word(golden, j)).to_double() -
          values[j].to_double()).abs(),
        )
      }
      assert_true(
        maximum <= 0.05,
        msg="independent equation full-logit tolerance",
      )
    }
    if sample.proposal is Some(proposal) {
      let branch = Emulator::new(source)
      for (address, value) in serial.ram {
        branch.ram[address] = value
      }
      let expected = execute(branch, pairs[sample.position].second(), proposal)
      assert_eq(
        @fs.read_file(output + "/round\{i}-lane1.bin").binary(),
        expected,
        msg="lane1 full logits including rejected proposal",
      )
      assert_eq(Some(selected(expected)), sample.target1)
      if sample.emitted >= 2 {
        serial = branch
        if reference is Some(reference) {
          ignore(reference.step(proposal, sample.position + 1))
        }
      }
      if sample.proposal2 is Some(draft2) {
        // Even after a first rejection, lane 2 must be checked against
        // lane 1's tentative KV. Do not publish that KV after a rejection.
        let suffix = Emulator::new(source)
        for (addr, value) in branch.ram {
          suffix.ram[addr] = value
        }
        let golden2 = execute(suffix, plans[sample.position + 2], draft2)
        assert_eq(
          @fs.read_file(output + "/round\{i}-lane2.bin").binary(),
          golden2,
          msg="lane2 complete logits including rejected suffix",
        )
        assert_eq(Some(selected(golden2)), sample.target2)
        if sample.emitted == 3 {
          serial = suffix
        }
      }
    }
    records.push({
      "round": i,
      "position": sample.position,
      "proposal": sample.proposal,
      "proposal2": sample.proposal2,
      "emitted": sample.emitted,
      "exact_logit_words": if sample.proposal2 is Some(_) {
        455808
      } else if sample.proposal is Some(_) {
        303872
      } else {
        151936
      },
    })
    @fs.write_file(
      output + "/progress.json",
      Json(records.copy()).stringify(indent=2),
    )
    println("DUV1 physical full-logit validation round=\{i}")
  }
  @fs.write_file(
    output + "/PASS",
    "Exact ordered BF16/FP32 target logits, all active contexts and rejected branches.\n",
    create_mode=CreateNew,
  )
}

///|
async fn reuse_speculative_validation(
  prompt : Array[Int32],
  trial : SpeculativeTrial,
  prior : String,
  output : String,
) -> Unit {
  assert_true(@fs.exists(prior + "/PASS"))
  for p in 0..<(prompt.length() - 1) {
    let name = "/prefill-p\{p}.bin"
    assert_eq(
      @fs.read_file(output + name).binary(),
      @fs.read_file(prior + name).binary(),
    )
  }
  for i, sample in trial.samples {
    for
      lane in 0..<(if sample.proposal2 is Some(_) {
        3
      } else if sample.proposal is Some(_) {
        2
      } else {
        1
      }) {
      let name = "/round\{i}-lane\{lane}.bin"
      let bytes = @fs.read_file(output + name).binary()
      assert_eq(bytes.length(), 607744)
      assert_eq(
        bytes,
        @fs.read_file(prior + name).binary(),
        msg="complete repeated replay logits",
      )
    }
  }
  @fs.write_file(
    output + "/PASS",
    "Complete bytes equal to independently validated identical branches: " +
    prior +
    "\n",
    create_mode=CreateNew,
  )
}
