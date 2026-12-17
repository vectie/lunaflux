///|
/// Time the captured launch chain including parameter upload and result
/// retirement. Use a repeated fixed frame to avoid timing CPU plan creation.
fn measure_pair(
  context : @device.Context,
  logits : @device.Allocation,
  old : @gpu.BatchedDeviceSampler,
  fresh : @gpu.BatchedDeviceSampler,
  v : Int32,
  rows : Int32,
  live : Int32,
) -> Unit raise {
  let raw = Array::makei(v, i => Float::from_int(i * 37 % 401 - 200) / 16.0F)
  let values = raw.map(x => x.to_double())
  let payload = FixedArray::makei(v * rows * 4, i => {
    let bits = raw[i / 4 % v].reinterpret_as_uint()
    (bits >> (i % 4 * 8)).to_byte()
  })
  context.copy_from_fixed_host(
    logits,
    payload,
    0L,
    0L,
    payload.length().to_int64(),
  )
  let p = @inference.SamplingParameters::sample(
    temperature=1.0,
    top_p=0.95,
    inference(v),
  )
  let input = frame(v, rows, live, 1, fixed=p)
  let limits = @sampling.SamplingLimits::new(rows, v)
  let scratch = @sampling.SamplerScratch::new(v, limits)
  let expected = Array::makei(live, row => {
    @sampling.stochastic_sample_at(
      values[:],
      p,
      limits,
      @inference.SamplingSeed::new((row + 17).to_uint64()),
      1,
      scratch,
    ).token_id()
  })
  let clock = @clock.MonotonicClock::system()
  fn measure(
    owner : @gpu.BatchedDeviceSampler,
    passes : Int32,
  ) -> Double raise {
    let start = clock.now_millis()
    for _ in 0..<passes {
      owner.prepare(input)
      owner.begin()
      while !owner.poll() {

      }
      for row in 0..<live {
        guard owner.token_at(row) == expected[row] else {
          fail("sample differs from CPU")
        }
      }
    }
    (clock.now_millis() - start).to_double() * 1000.0 / passes.to_double()
  }
  ignore(measure(old, 4))
  ignore(measure(fresh, 4))
  for trial in 0..<5 {
    let (a, b) = if trial % 2 == 0 {
      (measure(old, 48), measure(fresh, 48))
    } else {
      let candidate = measure(fresh, 48)
      (measure(old, 48), candidate)
    }
    println(
      "tokens=\{v} rows=\{live} trial=\{trial} old_us=\{a} new_us=\{b} bitwise=true maxabs=0 oracle_maxabs=0",
    )
  }
}
