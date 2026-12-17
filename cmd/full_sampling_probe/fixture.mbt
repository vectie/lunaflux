///|
/// Each probe case uses its ordinal as the sample index.
let boundary_k : Array[Int32] = [2047, 2048, 2049, 4095, 4096, 4097]

///|
let probe_positions : Int32 = 28 + boundary_k.length()

///|
fn inference(v : Int32) -> @inference.InferenceLimits raise {
  @inference.InferenceLimits::new(
    max_text_bytes=128,
    max_input_tokens=16,
    max_new_tokens=probe_positions,
    max_context_tokens=probe_positions,
    max_token_id=v - 1,
    max_stop_token_ids=1,
    max_stop_strings=1,
    max_stop_string_bytes=1,
    max_trace_bytes=16,
    max_cache_scope_bytes=16,
    max_decoded_delta_bytes=16,
    max_deadline_millis=60000UL,
    max_top_k=v,
    max_temperature=4.0,
  )
}

///|
fn parameters(kind : Int32, v : Int32) -> @inference.SamplingParameters raise {
  match kind % 6 {
    0 => @inference.SamplingParameters::greedy()
    1 => @inference.SamplingParameters::sample(temperature=0.7, inference(v))
    2 =>
      @inference.SamplingParameters::sample(
        temperature=1.0,
        top_k=7,
        inference(v),
      )
    3 =>
      @inference.SamplingParameters::sample(
        temperature=1.5,
        top_p=0.8,
        inference(v),
      )
    4 =>
      @inference.SamplingParameters::sample(
        temperature=0.3,
        top_k=v,
        top_p=1.0,
        inference(v),
      )
    _ =>
      @inference.SamplingParameters::sample(
        temperature=1.0,
        top_k=1,
        top_p=0.01,
        inference(v),
      )
  }
}

///|
fn frame(
  v : Int32,
  rows : Int32,
  live : Int32,
  iteration : Int32,
  fixed? : @inference.SamplingParameters,
) -> @wire.ValidatedPlanFrame raise {
  let limits = @protocol.WorkerProtocolLimits::new(
    max_prefill_rows=rows,
    max_decode_rows=rows,
    max_plan_rows=rows,
    max_plan_tokens=rows * 2,
    max_plan_pages=rows,
    max_capabilities=rows,
    max_completion_slots=rows,
    max_sequence_tokens=probe_positions,
    max_token_id=v - 1,
  )
  let owner = @protocol.SchedulePlanBuffer::new(limits)
  let allocator = @page_allocator.PageAllocator::new(
    @page_allocator.PageAllocatorLimits::new(
      page_capacity=rows,
      max_run_pages=rows,
      max_active_references_per_page=4,
      max_cached_references_per_page=4,
    ),
  )
  // Even a zero-output partial prefill uploads and retires its parameter lane.
  for row in 0..<live.max(1) {
    let pages = [allocator.allocate_one()]
    let capabilities = [@plan.KernelCapabilityId::paged_causal_attention()]
    if live == 0 {
      owner.append_prefill(
        request_id=@inference.RequestId::new(1UL),
        request_generation=@inference.RequestGeneration::initial(),
        sequence_token_start=0,
        tokens=[1],
        pages~,
        capabilities~,
        completion_slot=@protocol.CompletionSlot::new(0, limits),
      )
    } else {
      owner.append_final_prefill(
        request_id=@inference.RequestId::new(row.to_uint64() + 1UL),
        request_generation=@inference.RequestGeneration::initial(),
        sequence_token_start=0,
        tokens=[1],
        pages~,
        capabilities~,
        sampling=match fixed {
          Some(p) => p
          None => parameters(iteration + row, v)
        },
        sampling_seed=@inference.SamplingSeed::new((row + 17).to_uint64()),
        sample_index=iteration,
        completion_slot=@protocol.CompletionSlot::new(row, limits),
      )
    }
  }
  let submitted = owner.submit_wire(
    sequence_value=1UL,
    model_plan_generation_value=1UL,
    token_budget=live.max(1),
    has_previous=false,
    previous_sequence_value=0UL,
    loaded_generation_value=1UL,
  )
  @wire.PlanFrameBuffer::new(limits, inference(v)).encode_plan(submitted)
}

///|
fn run_cases(
  context : @device.Context,
  logits : @device.Allocation,
  sampler : @gpu.BatchedDeviceSampler,
  v : Int32,
  rows : Int32,
) -> Unit raise {
  let payload = FixedArray::make(v * rows * 4, b'\x00')
  let values = Array::make(v, 0.0)
  let limits = @sampling.SamplingLimits::new(rows, v)
  let scratch = @sampling.SamplerScratch::new(v, limits)
  let expected = FixedArray::make(rows, -1)
  // A complete cooperative read, a second one, and the scalar remainder
  // must all agree with the independent CPU fold, including their edges.
  let edges = boundary_k.filter(k => k <= v)
  let cases = 28 + edges.length()
  for iteration in 0..<cases {
    // Uniform logits put 0.5 exactly on a CDF entry. Check the two
    // neighbours as well. Case 27 has a long tail of zero weights.
    let fixed = if iteration >= 28 {
      Some(
        @inference.SamplingParameters::sample(
          temperature=0.9,
          top_k=edges[iteration - 28],
          top_p=0.95,
          inference(v),
        ),
      )
    } else if iteration >= 24 {
      let top_p = match iteration {
        24 => 0.5
        25 => 0.49999999999999994
        26 => 0.5000000000000001
        _ => 1.0
      }
      Some(
        @inference.SamplingParameters::sample(
          temperature=1.0,
          top_k=8,
          top_p~,
          inference(v),
        ),
      )
    } else {
      None
    }
    let live = if iteration == 7 {
      0
    } else if iteration % 3 == 0 {
      1
    } else {
      rows
    }
    for row in 0..<rows {
      for token in 0..<v {
        // Many ties, signed values and F32 increments lost by BF16 conversion.
        let x = if iteration == 27 && token >= 2 {
          -1000.0F
        } else if iteration == 8 || (iteration >= 24 && iteration <= 27) {
          0.0F
        } else {
          (Float::from_int((token * 17 + row * 13) % 29) - 14.0F) * 0.03125F +
          Float::from_int(token % 3) * 0.00001F
        }
        values[token] = x.to_double()
        let bits = if iteration == 9 && token == v - 1 {
          0x7fc00000U
        } else {
          x.reinterpret_as_uint()
        }
        for b in 0..<4 {
          payload[(row * v + token) * 4 + b] = ((bits >> (b * 8)) & 255U).to_byte()
        }
      }
      let p = match fixed {
        Some(p) => p
        None => parameters(iteration + row, v)
      }
      expected[row] = if iteration == 9 {
        -1
      } else if p.mode() == Greedy {
        @sampling.greedy(values[:], limits).token_id()
      } else {
        @sampling.stochastic_sample_at(
          values[:],
          p,
          limits,
          @inference.SamplingSeed::new((row + 17).to_uint64()),
          iteration,
          scratch,
        ).token_id()
      }
    }
    context.copy_from_fixed_host(
      logits,
      payload,
      0L,
      0L,
      payload.length().to_int64(),
    )
    let input = frame(v, rows, live, iteration, fixed?)
    // A repetition must consume the same row seed/index rather than any global RNG.
    for _ in 0..<2 {
      sampler.prepare(input)
      sampler.begin()
      while !sampler.poll() {

      }
      for row in 0..<live {
        let actual = sampler.token_at(row)
        guard actual == expected[row] else {
          fail(
            "case=\{iteration} row=\{row} expected=\{expected[row]} actual=\{actual}",
          )
        }
      }
    }
  }
  println(
    "cases=\{cases} repeats=2 full_f32=true unrestricted_k=true top_p=true nonfinite=true zero_output=true",
  )
}
