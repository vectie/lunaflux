///|
async fn main {
  if @env.args() is [_] {
    inherited_worker() catch {
      error => {
        @stdio.stderr.write("GLM worker failed: \{Repr(error)}\n")
        @process.exit_failure()
      }
    }
    return
  }
  guard @env.args() is [_, mode, kernel_root, manifest] else {
    fail("plan|traffic|traffic-sites|export|rank1|serve KERNEL_ROOT MANIFEST")
  }
  let kernels = @approved_fs.ApprovedRoot::open_absolute(kernel_root)
  defer kernels.close()
  let plan = parse_plan(read_bounded(kernels, manifest, 65536L))
  guard plan.kernel_root == kernel_root else { fail("kernel root mismatch") }
  let root = @approved_fs.ApprovedRoot::open_absolute(plan.model_root)
  defer root.close()
  if mode == "traffic" || mode == "traffic-sites" {
    let spec = inspect_spec(root)
    for ordinal in 0..<2 {
      let stage = plan.stage(spec, ordinal)
      defer stage.close()
      if mode == "traffic-sites" {
        for site in stage.tensor_sites() {
          let operation = site.layer * 3 + site.sublayer
          println(
            "rank=\{ordinal} layer=\{site.layer} sparse=\{site.sparse} sublayer=\{site.sublayer} operation=\{operation} bytes_per_row=\{site.bytes_per_row}",
          )
        }
      }
      let p = stage.tensor_payload()
      let per_row = p.attention_per_row + p.ffn_per_row
      println(
        "rank=\{ordinal} reductions=\{p.reductions} attention_bytes_per_row=\{p.attention_per_row} ffn_bytes_per_row=\{p.ffn_per_row} largest_reduction_bytes_per_row=\{p.largest_reduction_per_row} vocabulary_bytes_per_step=\{p.vocabulary_per_step} single_row_input_bytes=\{per_row+p.vocabulary_per_step}",
      )
    }
    return
  }
  if mode == "rank1" {
    run_rank(plan, root, kernels, None, None)
    return
  }
  if mode == "export" || mode == "plan" {
    let spec = inspect_spec(root)
    let tokenizer = plan.load_tokenizer(root, spec)
    let inference = plan.inference(spec, tokenizer)
    println(
      "decoded_piece_bytes=\{tokenizer.maximum_decoded_piece_bytes()} decoded_delta_bytes=\{inference.max_decoded_delta_bytes()}",
    )
    ignore(
      plan.preparation_storage(
        tokenizer,
        inference,
        @framed.FramedWireLimits::new(inference, max_frame_bytes=2097152),
      ),
    )
    let checkpoint = inspect_checkpoint(root, kernels, plan)
    for ordinal in 0..<2 {
      let stage = plan.stage(spec, ordinal)
      defer stage.close()
      let required = stage.required_device_bytes(checkpoint) +
        plan.extra_bytes(stage, ordinal)
      println(
        "capacity rank=\{ordinal} planned_total=\{required+plan.reserve} budget=\{plan.budget} context=\{plan.context} slots=\{plan.slots} physical_pages=\{plan.history().geometry().1} full_context_concurrency=\{plan.history_capacity.resident_sequences_at(plan.context).unwrap()}",
      )
      if mode == "plan" {
        continue
      }
      guard required <= plan.budget - plan.reserve else {
        fail("GLM exceeds memory envelope before export")
      }
      @fs.write_file(
        kernel_root + "/rank\{ordinal}.cu",
        stage.source_bytes(read_ahead_bytes?=plan.execution.read_ahead_bytes),
        create_mode=CreateNew,
      )
      println(
        "export rank=\{ordinal} total=\{required+plan.reserve} executable=\{plan.executable} \{plan.sparse_description()}",
      )
    }
    if mode == "plan" {
      return
    }
    let sampling = @sampling.FullVocabularySamplingProgram::new(
      values=spec.vocabulary_size(),
      maximum_rows=plan.slots,
      maximum_workspace_bytes=plan.reserve / 8L,
    ).unwrap()
    @fs.write_file(
      kernel_root + "/sampling.cu",
      @sampling_source.source(sampling),
      create_mode=CreateNew,
    )
    return
  }
  if mode == "serve" {
    serve(plan, manifest, root, kernels)
    return
  }
  fail("unknown GLM service operation")
}
