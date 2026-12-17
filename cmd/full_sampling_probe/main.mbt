///|
async fn main {
  guard @env.args() is [_, mode, path, vocabulary, maximum_rows, .. rest] else {
    fail(
      "export|run FILE VOCABULARY MAXIMUM_ROWS | pair OLD VOCABULARY MAXIMUM_ROWS NEW LIVE",
    )
  }
  guard (mode == "pair" && rest.length() == 2) ||
    (mode != "pair" && rest.length() == 0) else {
    fail("unexpected probe arguments")
  }
  let v = @string.parse_int(vocabulary)
  let rows = @string.parse_int(maximum_rows)
  guard v >= 9 && v <= 262144 && rows >= 1 && rows <= 8 else {
    fail("fixture geometry")
  }
  let program = @physical.FullVocabularySamplingProgram::new(
    values=v,
    maximum_rows=rows,
    maximum_workspace_bytes=67108864L,
  ).unwrap()
  match mode {
    "export" =>
      @fs.write_file(
        path,
        @utf8.encode(@source.source(program)),
        create_mode=CreateNew,
      )
    "run" | "pair" => {
      let context = @device.open_context(0)
      defer (context.close() catch { _ => () })
      let device_module = context.load_module(@fs.read_file(path).binary())
      defer (device_module.close() catch { _ => () })
      let logits = context.allocate(v.to_int64() * rows.to_int64() * 4L)
      defer (logits.close() catch { _ => () })
      let sampler = @gpu.BatchedDeviceSampler::new(
        context,
        device_module,
        logits,
        program,
        maximum_device_bytes=71303168L,
        maximum_host_bytes=1048576L,
      )
      defer (sampler.close() catch { _ => () })
      run_cases(context, logits, sampler, v, rows)
      if mode == "pair" {
        guard rest is [candidate, count] else { fail("pair requires NEW LIVE") }
        let live = @string.parse_int(count)
        guard live > 0 && live <= rows else { fail("invalid live rows") }
        let other = context.load_module(@fs.read_file(candidate).binary())
        defer other.close()
        let fresh = @gpu.BatchedDeviceSampler::new(
          context,
          other,
          logits,
          program,
          maximum_device_bytes=71303168L,
          maximum_host_bytes=1048576L,
        )
        defer fresh.close()
        run_cases(context, logits, fresh, v, rows)
        measure_pair(context, logits, sampler, fresh, v, rows, live)
      }
      sampler.close()
      sampler.close()
      logits.close()
      device_module.close()
      context.close()
      println("full_sampling_actual_owner=pass context_closed=true")
    }
    _ => fail("export|run")
  }
}
