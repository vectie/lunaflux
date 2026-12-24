///|
async fn run_flash1214_plan(model_root : String, out_dir : String?) -> Unit {
  let root = @approved_fs.ApprovedRoot::open_absolute(model_root)
  defer root.close()
  let bytes = read_bounded(root, "config.json", 1048576L)
  let spec = @config.parse_spec_bytes(bytes, max_bytes=1048576, max_depth=32)
  let stage0 = @deepseek.Flash1214Tp2StagePlan::new(spec, rank=0)
  let stage1 = @deepseek.Flash1214Tp2StagePlan::new(spec, rank=1)
  println(
    "DeepSeek-V4.1-Flash-1214 TP2 plan: layers=\{spec.layer_count()} hidden=\{spec.hidden_size()} experts=\{spec.routed_expert_count()} parallel_streams=\{stage0.parallel_streams()} rank0_exl3_bytes=\{stage0.exl3_weight_bytes()} rank1_exl3_bytes=\{stage1.exl3_weight_bytes()} fp8_kv_pool_bytes=\{stage0.fp8_kv_pool_bytes()} engram_gpu_bytes=\{stage0.engram_plan().gpu_budget_bytes()} total_gpu_bytes=\{stage0.total_gpu_budget_bytes()}",
  )
  if out_dir is Some(dir) {
    let cu : Bytes = stage0.aot_source_bytes()
    @fs.write_file(
      dir + "/dsv41_flash1214.cu",
      cu,
      create_mode=CreateOrTruncate,
    )
    println("exported \{dir}/dsv41_flash1214.cu (\{cu.length()} bytes)")
  }
}
