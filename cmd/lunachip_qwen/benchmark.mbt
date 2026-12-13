///|
async fn benchmark(
  source : Source,
  plans : Array[@qwen.DecodeStep],
  tokenizer : @tokenizer.TokenizerSpec,
  prompt : Array[Int32],
  generation : Int32,
  output : String,
  endpoint : String,
  qualification : String,
  clock_report~ : String?,
  loader_ab~ : Bool = false,
  unary_ab~ : Bool = false,
  generate~ : Bool = false,
  require_resident_weights~ : Bool = false,
  fast~ : Bool = false,
  chain~ : Bool = false,
  pairs~ : Array[@qwen.DualVectorDecode]? = None,
  triples~ : Array[@qwen.TripleVectorDecode]? = None,
) -> Unit {
  guard endpoint.has_prefix("127.0.0.1:") else { fail("loopback required") }
  let connection = @socket.Tcp::connect(@socket.Addr::parse(endpoint))
  defer connection.close()
  let jtag = Jtag::{
    connection,
    sequence: 0,
    owner: @device.LaunchOwner::new(),
  }
  let (jtag_hz, hz) = benchmark_transport(jtag.request("I"))
  let transport = if jtag_hz is None { "pcie-xdma" } else { "jtag" }
  if clock_report is Some(path) {
    assert_eq(
      hz,
      routed_core_clock(@fs.read_file(path).text()),
      msg="bridge and local routed clocks differ",
    )
  }
  let meta = jtag.request("META").split(" ").to_array()
  assert_eq(meta.length(), 2)
  assert_eq(@string.parse_int64(meta[0]), source.file.stamp().byte_count())
  assert_eq(
    decode_hex(meta[1]),
    read_range(source.file, 0L, source.payload.to_int()),
  )
  for
    (address, value) in [
      (0x80000000UL, 15U),
      (0x80100000UL, 0x50423330U),
      (0x80100004UL, 0x10001U),
      (0x80100080UL, 0x80000000U),
      (0x80100084UL, 0U),
      (0x80100088UL, 31U),
      (0x80100090UL, 1U),
    ] {
    assert_eq(jtag.word(address), value)
  }
  if chain {
    assert_eq(jtag.word(0x8010009cUL), 0x43484e31U)
  }
  let cache = unary_ab ||
    generate ||
    require_resident_weights ||
    pairs is Some(_)
  let dual_hardware = jtag.word(0x801002ccUL) == 0x44555631U
  if wb_profile_enabled() {
    assert_true(triples is Some(_))
    assert_eq(
      jtag.word(0x80100300UL),
      0x57423131U,
      msg="WB11 required before upload",
    )
  }
  if triples is Some(t) {
    assert_true(
      dual_hardware && pairs is Some(_) && t.length() == plans.length() - 2,
    )
    assert_eq(
      jtag.word(0x801002e8UL),
      0x54563331U,
      msg="TV31 required before upload",
    )
  }
  let dual_layout = match plans[0].adaptive_weight_plan() {
    Some(weights) => weights.uses_dual_vector_layout()
    None => false
  }
  assert_eq(
    dual_hardware,
    dual_layout,
    msg="DUV1 requires its row512 layout; select the speculative profile before upload",
  )
  if dual_hardware {
    let stream512 = jtag.word(0x801002dcUL) == 0x53353132U
    assert_eq(
      stream512,
      plans[0].adaptive_weight_plan().unwrap().uses_stream512(),
      msg="S512 request geometry differs from device capability; set PBLAZE3_STREAM512 before preparation",
    )
    @fs.write_file(
      output + "/stream-geometry.json",
      (
        {
          "capability": if stream512 {
            "S512"
          } else {
            "DUV1-short"
          },
          "full_row_group": 512,
          "full_group_stream_slots": if stream512 {
            128
          } else {
            16
          },
          "slot_logical_bytes": 2048,
          "tail_group_stream_slots": 16,
        } : Json).stringify(indent=2) +
      "\n",
      create_mode=CreateNew,
    )
  }
  if pairs is Some(paired_plans) {
    assert_true(chain && fast && !generate && !unary_ab && !loader_ab)
    assert_true(dual_hardware, msg="DUV1 required")
    let shared = paired_plans[0].uses_shared_load()
    let rows2 = paired_plans[0].uses_gemv_rows2()
    assert_true(paired_plans.iter().all(p => p.uses_gemv_rows2() == rows2))
    if rows2 {
      assert_eq(
        jtag.word(0x801002e4UL),
        0x47325231U,
        msg="G2R1 required before publishing paired scratch GEMV",
      )
    }
    @fs.write_file(
      output + "/gemv-rows2.json",
      gemv_rows2_plan_report(paired_plans).stringify(indent=2) + "\n",
      create_mode=CreateNew,
    )
    assert_true(paired_plans.iter().all(p => p.uses_shared_load() == shared))
    if shared {
      assert_eq(
        jtag.word(0x801002e0UL),
        0x534c4431U,
        msg="SLD1 required before publishing shared LOAD instructions",
      )
    }
    @fs.write_file(
      output + "/shared-load.json",
      shared_load_plan_report(paired_plans).stringify(indent=2),
      create_mode=CreateNew,
    )
    jtag.set_word(0x801002d0UL, 151936U)
    if triples is Some(_) {
      jtag.set_word(0x801002ecUL, 151936U)
    }
  }
  jtag.configure_metadata_prefetch(output)
  jtag.admit_descriptor_prefetch(plans, output)
  if plans[0].uses_lossless_e14() {
    assert_eq(
      jtag.word(0x801002a8UL),
      if plans[0].adaptive_weight_plan() is Some(_) {
        0x45313231U
      } else if plans[0].paired_weight_plan() is Some(_) {
        0x45313331U
      } else if plans[0].uses_subtile_weights() {
        0x45313434U
      } else if plans[0].uses_contiguous_weights() {
        0x45313433U
      } else if plans[0].uses_context16() {
        0x45313432U
      } else {
        0x45313431U
      },
      msg="E141 hardware capability required",
    )
  }
  if plans[0].uses_indirect_bf16() {
    assert_eq(jtag.word(0x801002a0UL), 0x42463136U)
  }
  if plans[0].uses_fused_swiglu() {
    assert_eq(
      jtag.word(0x801002a4UL),
      0x53574731U,
      msg="SWG1 hardware capability required",
    )
  }
  if cache {
    assert_eq(jtag.word(0x80100260UL), 0x53465531U)
  }
  let id = if cache {
    Some(resident_identity(source, plans, pairs~, triples~))
  } else {
    None
  }
  let (reuse_weights, reuse_programs) = match id {
    Some(id) => jtag.resident_matches(id)
    None => (false, false)
  }
  guard !require_resident_weights || reuse_weights else {
    let name = if generate { "generate-warm" } else { "benchmark-warm" }
    fail("\{name} requires matching weights in board DDR; no weights uploaded")
  }
  if cache {
    jtag.set_word(0x80100264UL, 0U)
  }
  if loader_ab || cache {
    assert_eq(jtag.word(0x80100240UL), 0x50425231U)
    jtag.set_word(0x80100244UL, 0U)
  }
  jtag.set_word(0x8010003cUL, 0U)
  if fast {
    assert_eq(jtag.word(0x80100094UL), 1U)
    // Select the contiguous counter mirror and single-word busy polling.
    assert_eq(jtag.request("FAST"), "1")
    jtag.set_word(0x80100044UL, 151936U)
  }
  if cache && !reuse_programs {
    // Invalidate before touching a resident region. A failed upload cannot
    // publish a partial bundle. A reset during upload clears the CSR.
    if !reuse_weights {
      jtag.set_word(0x8010029cUL, 0U)
      jtag.write(record_address, words_bytes(Array::make(16, 0U)[:]))
      jtag.set_word(0x8010029cUL, 1U)
    } else {
      jtag.write(record_address + 32UL, words_bytes(Array::make(8, 0U)[:]))
    }
  }
  if !reuse_weights {
    jtag.qualify(qualification, output)
    @fs.mkdir(output + "/resident-qualification")
    jtag.qualify(
      qualification,
      output + "/resident-qualification",
      resident=source.layout.reserve().address + 131072UL,
    )
    if chain {
      @fs.mkdir(output + "/chain-qualification")
      jtag.qualify(
        qualification,
        output + "/chain-qualification",
        resident=source.layout.reserve().address + 131072UL,
        chain=true,
      )
    }
    // Transport qualification is outside timing and outside every model region.
    for round in 0..<16 {
      let probe = Bytes::from_array(
        Array::makei(65536, i => {
          ((i * 37 + i / 251 + round * 71) % 256).to_byte()
        })[:],
      )
      let address = source.layout.reserve().address + 3584UL
      jtag.write(address, probe)
      assert_eq(jtag.read(address, probe.length()), probe)
    }
  }
  let upload_start = @bench.monotonic_clock_start()
  let verify_weights = !cache ||
    @env.get_env_var("PBLAZE3_VERIFY_WEIGHTS") == Some("1")
  let uploaded = if reuse_weights {
    0L
  } else {
    jtag.upload_weights(
      source,
      output,
      verify=verify_weights,
      lossless_e14=plans[0].uses_lossless_e14(),
      context16=plans[0].uses_context16(),
      contiguous_weights=plans[0].uses_contiguous_weights(),
      subtile_weights=plans[0].uses_subtile_weights(),
      paired_weights=plans[0].paired_weight_plan(),
      adaptive_weights=plans[0].adaptive_weight_plan(),
    )
  }
  let upload_us = @bench.monotonic_clock_end(upload_start)
  let programs = jtag.upload_programs(
    source,
    plans,
    output,
    reuse=reuse_programs,
  )
  let paired_programs = match pairs {
    Some(pairs) =>
      Some(
        jtag.upload_verification_programs(
          source,
          pairs.map(p => p.program()),
          "resident-paired-programs.json",
          programs,
          output,
          reuse=reuse_programs,
        ),
      )
    None => None
  }
  let triple_run = if triples is Some(t) {
    let launches = jtag.upload_verification_programs(
      source,
      t.map(p => p.program()),
      "resident-triple-programs.json",
      paired_programs.unwrap(),
      output,
      reuse=reuse_programs,
    )
    Some(TripleRun::{ plans: t, launches, })
  } else {
    None
  }
  if id is Some(identity) {
    if !reuse_programs {
      if !reuse_weights {
        assert_true(
          source.file.stamp() == identity.source_stamp,
          msg="checkpoint changed during upload",
        )
        assert_eq(
          jtag.request("DIGEST"),
          identity.checkpoint,
          msg="transport checkpoint changed during upload",
        )
        jtag.write(record_address, identity.weights)
      }
      jtag.write(record_address + 32UL, identity.programs)
    }
    assert_eq(jtag.word(0x8010029cUL), 1U, msg="DDR reset during preparation")
    let record : Json = {
      "checkpoint_sha256": identity.checkpoint,
      "host_transport": transport,
      "weights_reused": reuse_weights,
      "programs_reused": reuse_programs,
      "weight_bytes_uploaded": uploaded,
      "weight_bytes_read_back": Json(if verify_weights { uploaded } else { 0L }),
      "weight_upload_us": upload_us,
    }
    @fs.write_file(
      output + "/residency.json",
      record.stringify(indent=2),
      create_mode=CreateNew,
    )
  }
  if fast {
    for plan in plans {
      jtag.write(plan.constants_address(), plan.constants())
    }
  }
  // The control and candidate share this upload and the same routed image.
  let launches = if pairs is Some(_) {
    programs.map(speculative_chains)
  } else if chain {
    programs.map(xs => [packed_chain(xs)])
  } else {
    programs
  }
  if pairs is Some(pairs) {
    benchmark_speculation(
      jtag,
      source,
      plans,
      pairs,
      launches,
      paired_programs.unwrap(),
      triple_run,
      tokenizer,
      prompt,
      generation,
      output,
      hz,
    )
    return
  }
  if generate {
    let trial = resident_trial(
      jtag,
      source,
      plans,
      launches,
      prompt,
      generation,
      fast=true,
      chain=true,
      capture=false,
    )
    let answer = tokenizer.decode_text(
      trial.tokens[prompt.length():],
      special_policy=Preserve,
    )
    let result : Json = {
      "host_transport": transport,
      "jtag_clock_hz": jtag_hz,
      "core_clock_hz": hz,
      "tokens": trial.tokens,
      "generated_text": answer,
      "host_us": trial.host_us,
      "positions": trial.samples.map(s => {
        sample_json(s, prompt.length(), true, hz)
      }),
    }
    @fs.write_file(
      output + "/generation.json",
      result.stringify(indent=2),
      create_mode=CreateNew,
    )
    println(answer)
    return
  }
  let loader_samples : Array[Json] = []
  // The existing detail CSRs surround a whole trial, outside its timer.
  // Warm diagnostics must not toggle the unary implementation or reinstall
  // a resident model merely to read these already available counters.
  let core_detail = unary_ab ||
    @env.get_env_var("PBLAZE3_CORE_DETAIL") == Some("1")
  if unary_ab {
    jtag.set_word(0x80100264UL, 1U)
  }
  if loader_ab {
    jtag.set_word(0x80100244UL, 1U)
  }
  let control = if chain && !require_resident_weights {
    Some(
      measure_trials(
        jtag,
        source,
        plans,
        if loader_ab || unary_ab {
          launches
        } else {
          programs
        },
        prompt,
        generation,
        fast~,
        chain=loader_ab || unary_ab,
        core_detail=unary_ab,
        loader_samples=if loader_ab || unary_ab {
          Some(loader_samples)
        } else {
          None
        },
      ),
    )
  } else {
    None
  }
  if loader_ab {
    jtag.set_word(0x80100244UL, 0U)
  }
  if unary_ab {
    jtag.set_word(0x80100264UL, 0U)
  }
  let trials = measure_trials(
    jtag,
    source,
    plans,
    launches,
    prompt,
    generation,
    fast~,
    chain~,
    core_detail~,
    loader_samples=if loader_ab || core_detail {
      Some(loader_samples)
    } else {
      None
    },
  )
  if loader_ab || core_detail {
    @fs.write_file(
      output +
      (if core_detail {
        "/core-detail-counters.json"
      } else {
        "/loader-counters.json"
      }),
      Json(loader_samples).stringify(indent=2),
      create_mode=CreateNew,
    )
  }
  if control is Some(legacy) {
    let reports : Array[Json] = []
    for i, trial in legacy {
      assert_eq(trial.tokens, trials[i].tokens)
      for j, sample in trial.samples {
        assert_eq(sample.logits, trials[i].samples[j].logits)
      }
      reports.push({
        "host_us": trial.host_us,
        "samples": trial.samples.map(s => {
          sample_json(s, prompt.length(), fast, hz)
        }),
      })
    }
    @fs.write_file(
      output +
      (if unary_ab {
        "/same-image-legacy-unary.json"
      } else if loader_ab {
        "/same-image-scalar-loader.json"
      } else {
        "/same-image-segment-control.json"
      }),
      Json::array(reports).stringify(indent=2),
      create_mode=CreateNew,
    )
  }
  // Timing is over. Persist raw observations before expensive validation, so
  // a reference failure preserves the actual measurement without claiming PASS.
  let metadata : Array[Json] = []
  for t, trial in trials {
    for sample in trial.samples {
      @fs.write_file(
        output + "/trial\{t}-p\{sample.position}-logits.bin",
        sample.logits,
        create_mode=CreateNew,
      )
    }
    let generated = trial.tokens.length() - prompt.length()
    let decode = trial.samples.filter(s => s.position >= prompt.length())
    let decode_us = decode.fold(init=0.0, (a, b) => a + b.host_us)
    metadata.push({
      "trial": t,
      "tokens": trial.tokens,
      "generated_tokens": generated,
      "generated_text": tokenizer.decode_text(
        trial.tokens[prompt.length():],
        special_policy=Preserve,
      ),
      "generation_host_us": trial.host_us,
      "generation_tokens_per_second": generated.to_double() *
      1000000.0 /
      trial.host_us,
      "decode_tokens": decode.length(),
      "decode_host_us": decode_us,
      "decode_tokens_per_second": if decode.is_empty() {
        0.0
      } else {
        decode.length().to_double() * 1000000.0 / decode_us
      },
      "deferred_logits_read_us": trial.deferred_read_us,
      "samples": trial.samples.map(s => {
        sample_json(s, prompt.length(), fast, hz)
      }),
    })
  }
  @fs.write_file(
    output + "/measurements.json",
    Json::array(metadata.copy()).stringify(indent=2),
    create_mode=CreateNew,
  )
  validate_trials(source, plans, trials, output)
  if loader_ab {
    // Outside both A/B runs. Retire the identical resident segments with a
    // separate snapshot per segment to isolate the unhideable first load.
    let split = resident_trial(
      jtag,
      source,
      plans,
      programs,
      prompt,
      generation,
      fast=true,
    )
    assert_eq(split.tokens, trials[0].tokens)
    assert_eq(split.samples.length(), trials[0].samples.length())
    for p, sample in split.samples {
      assert_eq(sample.logits, trials[0].samples[p].logits)
      assert_eq(sample.snapshots.length(), programs[p].length())
    }
    @fs.write_file(
      output + "/prefetch-segments.json",
      Json(split.samples.map(s => sample_json(s, prompt.length(), true, hz))).stringify(
        indent=2,
      ),
      create_mode=CreateNew,
    )
  }
  let result : Json = {
    "schema": if chain {
      "lunaflux.pblaze3-resident-benchmark/v3"
    } else if fast {
      "lunaflux.pblaze3-resident-benchmark/v2"
    } else {
      "lunaflux.pblaze3-resident-benchmark/v1"
    },
    "status": "PASS",
    "physical_execution": true,
    "device_reads_bf16_embedding": plans[0].uses_indirect_bf16(),
    "core_clock_hz": hz,
    "resident_chain_timing": jtag.owner.chain_timing(),
    "routed_clock_report": clock_report,
    "host_transport": transport,
    "jtag_clock_hz": jtag_hz,
    "queued_token_setup": chain &&
    fast &&
    @env.get_env_var("PBLAZE3_TOKEN_QUEUE") == Some("1"),
    "weight_bytes_uploaded_and_readback_verified": Json(
      if verify_weights {
        uploaded
      } else {
        0L
      },
    ),
    "weight_bytes_uploaded": uploaded,
    "weight_upload_us": upload_us,
    "weights_resident": true,
    "programs_resident_in_ddr": true,
    "instruction_staging": "FPGA DDR-to-program-RAM loader; counted separately",
    "timer": "monotonic microseconds",
    "warmup_generated_tokens": 1,
    "fpga_greedy": fast,
    "fused_swiglu": plans[0].uses_fused_swiglu(),
    "lossless_e14": plans[0].uses_lossless_e14(),
    "context16": plans[0].uses_context16(),
    "contiguous_weights": plans[0].uses_contiguous_weights(),
    "subtile_weights": plans[0].uses_subtile_weights(),
    "paired_e13": plans[0].paired_weight_plan() is Some(_),
    "adaptive_weights": plans[0].adaptive_weight_plan() is Some(_),
    "matrix_encoded_payload_bytes_per_token": if plans[0].adaptive_weight_plan()
      is Some(plan) {
      Json(plan.physical_bytes())
    } else {
      Json(0UL)
    },
    "matrix_metadata_read_bytes_per_token": if plans[0].adaptive_weight_plan()
      is Some(plan) {
      Json(plan.metadata_read_bytes())
    } else {
      Json(0UL)
    },
    "matrix_physical_weight_bytes_per_token": if plans[0].adaptive_weight_plan()
      is Some(plan) {
      Json(plan.physical_bytes() + plan.metadata_read_bytes())
    } else if plans[0].paired_weight_plan() is Some(plan) {
      Json(plan.physical_bytes())
    } else if plans[0].uses_lossless_e14() {
      Json(1042972672UL)
    } else {
      Json(1191968768UL)
    },
    "timed_output_bytes_per_position": if fast {
      4
    } else {
      607744
    },
    "timed_embedding_write_bytes_per_position": if plans[0].uses_indirect_bf16() {
      4
    } else {
      4096
    },
    "timing_includes": if plans[0].uses_indirect_bf16() {
      "resident BF16 embedding row address, argmax arm, packed program dispatch/polling, FPGA execution including embedding fetch and selected token read"
    } else if fast {
      "embedding, argmax arm, packed program dispatch/polling, FPGA execution and selected token read"
    } else {
      "embedding and constants, host dispatch/polling, FPGA execution, all logits download and host greedy sampling"
    },
    "timing_excludes": "preparation, initial upload, warm-up, filesystem evidence output and all ISA/equation reference execution",
    "trials": metadata,
  }
  @fs.write_file(
    output + "/benchmark-result.json",
    result.stringify(indent=2),
    create_mode=CreateNew,
  )
  println(
    "Resident physical benchmark PASS; full result: \{output}/benchmark-result.json",
  )
}
