///|
async fn benchmark_speculation(
  jtag : Jtag,
  source : Source,
  plans : Array[@qwen.DecodeStep],
  pairs : Array[@qwen.DualVectorDecode],
  singles : Array[Array[ResidentProgram]],
  paired : Array[Array[ResidentProgram]],
  triple : TripleRun?,
  tokenizer : @tokenizer.TokenizerSpec,
  prompt : Array[Int32],
  generation : Int32,
  output : String,
  hz : Int32,
) -> Unit {
  assert_eq(jtag.word(0x801002ccUL), 0x44555631U)
  let tokenization = draft_request("/tokenize", {
    "content": tokenizer.decode_text(prompt[:], special_policy=Preserve),
    "add_special": false,
  })
  guard tokenization is { "tokens": draft_tokens, .. } else {
    fail("draft tokenizer response")
  }
  assert_eq(
    draft_tokens,
    Json(prompt),
    msg="draft and target prompt tokenization",
  )
  // Both target and draft start each run from the same committed prompt.
  ignore(
    speculative_trial(
      jtag,
      source,
      plans,
      pairs,
      singles,
      paired,
      triple,
      prompt,
      generation.min(if triple is Some(_) { 3 } else { 2 }),
      use_draft=true,
    ),
  )
  let serial : Array[SpeculativeTrial] = []
  let trials : Array[SpeculativeTrial] = []
  for _ in 0..<3 {
    serial.push(
      speculative_trial(
        jtag,
        source,
        plans,
        pairs,
        singles,
        paired,
        triple,
        prompt,
        generation,
        use_draft=false,
      ),
    )
    trials.push(
      speculative_trial(
        jtag,
        source,
        plans,
        pairs,
        singles,
        paired,
        triple,
        prompt,
        generation,
        use_draft=true,
      ),
    )
  }
  @fs.write_file(
    output + "/speculative-measurements.json",
    (
      {
        "schema": if triple is Some(_) {
          "lunaflux.tv31-speculative-measurement/v1"
        } else {
          "lunaflux.duv1-speculative-measurement/v2"
        },
        "physical_execution": true,
        "status": "MEASURED_NOT_YET_VALIDATED",
        "core_clock_hz": hz,
        "draft_lookahead": @env.get_env_var("PBLAZE3_DRAFT_LOOKAHEAD") ==
        Some("1"),
        "timer_scope": "Generation wall time includes draft HTTP, CPU catchup/repair, embeddings, every PCIe chain launch, target execution, argmax and commit. Programs exceeding 65535 instructions split only at existing HALT boundaries. Raw per-launch snapshots and summed cycles are separate. FPGA prompt prefill reported separately. No reference, logit capture or weight/program upload in timer.",
        "single_vector_controls": serial,
        "max_window_width": if triple is Some(_) {
          3
        } else {
          2
        },
        "dual_vector_trials": if triple is None {
          trials
        } else {
          []
        },
        "triple_vector_trials": if triple is Some(_) {
          trials
        } else {
          []
        },
      } : Json).stringify(indent=2),
    create_mode=CreateNew,
  )
  for i, trial in trials {
    assert_eq(
      trial.tokens,
      serial[i].tokens,
      msg="speculation changed target greedy sequence",
    )
    if i > 0 {
      assert_eq(trial.tokens, trials[0].tokens)
    }
    for (label, sample) in [("serial", serial[i]), ("pair", trial)] {
      let path = output + "/validation-\{label}-\{i}"
      @fs.mkdir(path)
      ignore(
        speculative_trial(
          jtag,
          source,
          plans,
          pairs,
          singles,
          paired,
          triple,
          prompt,
          generation,
          use_draft=false,
          replay=Some(sample),
          capture_to=Some(path),
        ),
      )
      let previous = if label == "serial" { serial[0] } else { trials[0] }
      let mut same_branches = i > 0 &&
        sample.samples.length() == previous.samples.length()
      if same_branches {
        for j, a in sample.samples {
          let b = previous.samples[j]
          same_branches = same_branches &&
            a.position == b.position &&
            a.seed == b.seed &&
            a.proposal == b.proposal &&
            a.proposal2 == b.proposal2 &&
            a.target2 == b.target2 &&
            a.target0 == b.target0 &&
            a.target1 == b.target1 &&
            a.emitted == b.emitted
        }
      }
      if same_branches {
        reuse_speculative_validation(
          prompt,
          sample,
          output + "/validation-\{label}-0",
          path,
        )
      } else {
        validate_speculative_logits(
          source,
          plans,
          pairs,
          prompt,
          sample,
          path,
          independent_formula=label == "serial",
        )
      }
    }
  }
  fn statistics(trials : Array[SpeculativeTrial]) -> Json {
    let windows : Array[SpeculativeSample] = []
    for trial in trials {
      for sample in trial.samples {
        windows.push(sample)
      }
    }
    let total_us = trials.fold(init=0.0, (a, t) => a + t.host_us)
    let prefill_us = trials.fold(init=0.0, (a, t) => a + t.prefill_us)
    let tokens = windows.fold(init=0, (a, w) => a + w.emitted)
    let cycles = windows.fold(init=0UL, (a, w) => a + w.cycles.chain_cycles)
    let proposals = windows.filter(w => w.proposal is Some(_))
    let accepted = proposals.filter(w => w.proposal == Some(w.target0)).length()
    let weights = plans[0].adaptive_weight_plan().unwrap()
    let planned_bytes = (
        weights.physical_bytes() + weights.metadata_read_bytes()
      ) *
      windows.length().to_uint64()
    {
      "generated_tokens": tokens,
      "host_us": total_us,
      "fpga_prompt_prefill_host_us": prefill_us,
      "tokens_per_second_including_fpga_prompt_prefill": tokens.to_double() *
      1000000.0 /
      (total_us + prefill_us),
      "tokens_per_second": tokens.to_double() * 1000000.0 / total_us,
      "fpga_chain_cycles_per_committed_token": cycles.to_double() /
      tokens.to_double(),
      "draft_rounds": proposals.length(),
      "accepted_proposals": accepted,
      "second_proposals": windows.filter(w => w.proposal2 is Some(_)).length(),
      "accepted_second_proposals": windows.filter(w => w.emitted == 3).length(),
      "evaluated_positions": windows.fold(init=0, (a, w) => {
        a +
        (if w.proposal2 is Some(_) {
          3
        } else if w.proposal is Some(_) {
          2
        } else {
          1
        })
      }),
      "draft_wall_us": windows.fold(init=0.0, (a, w) => a + w.draft_us),
      "lookahead_request_us": windows.fold(init=0.0, (a, w) => {
        a + w.lookahead_request_us
      }),
      "lookahead_join_us": windows.fold(init=0.0, (a, w) => {
        a + w.lookahead_join_us
      }),
      "lookahead_requests": windows
      .filter(w => w.lookahead_request_us > 0.0)
      .length(),
      "lookahead_hits": windows.filter(w => w.used_lookahead).length(),
      "target_wall_us": windows.fold(init=0.0, (a, w) => a + w.target_us),
      "core_cycles": windows.fold(init=0UL, (a, w) => a + w.cycles.core_cycles),
      "loader_cycles": windows.fold(init=0UL, (a, w) => {
        a + w.cycles.loader_cycles
      }),
      "fpga_chain_cycles": cycles,
      "hardware_launches": windows.fold(init=0, (a, w) => {
        a + w.launches.length()
      }),
      "planned_physical_weight_bytes": planned_bytes,
      "planned_physical_weight_bytes_per_committed_token": planned_bytes.to_double() /
      tokens.to_double(),
      "wall_planned_weight_GB_s": planned_bytes.to_double() / total_us / 1000.0,
      "wall_planned_percent_MIG_peak": planned_bytes.to_double() /
      total_us /
      1000.0 /
      12.8 *
      100.0,
      "bandwidth_scope": "Plan-derived until reconciled with retained MIG counters; one shared weight pass per target window, including rejected work.",
    }
  }
  @fs.write_file(
    output + "/speculative-result.json",
    (
      {
        "schema": if triple is Some(_) {
          "lunaflux.tv31-speculative-result/v1"
        } else {
          "lunaflux.duv1-speculative-result/v2"
        },
        "status": "PASS",
        "physical_execution": true,
        "core_clock_hz": hz,
        "same_image_single_vector": statistics(serial),
        "speculative": statistics(trials),
        "historical_baseline_tokens_per_second": 10.825801405299446,
        "baseline_scope": "Historical DPF1 Hello/four-generated-token wall time, including first output, six trials. Hello/four-output trials here use the same generation interval; other prompts/lengths are separate workloads. Same-image control measures the new row512 profile.",
        "weights_programs_uploaded_inside_timer": 0,
        "logit_validation": "All 151936 words, all active lanes including rejected proposals, captured in separate exact-proposal replay; verified against ordered serial ISA. Every timed run has its own replay. Timed run output token IDs match replay.",
        "tokens": trials[0].tokens,
        "text": tokenizer.decode_text(
          trials[0].tokens[prompt.length():],
          special_policy=Preserve,
        ),
      } : Json).stringify(indent=2),
    create_mode=CreateNew,
  )
  println("DUV1_FULL_MODEL_SPECULATIVE_PHYSICAL_PASS")
}
