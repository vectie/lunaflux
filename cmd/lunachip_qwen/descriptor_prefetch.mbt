///|
fn descriptor_prefetch_enabled(value : String?) -> Bool raise {
  match value {
    None | Some("0") => false
    Some("1") => true
    Some(_) => fail("PBLAZE3_DESCRIPTOR_PREFETCH must be 0 or 1")
  }
}

///|
async fn Jtag::admit_descriptor_prefetch(
  self : Jtag,
  plans : Array[@qwen.DecodeStep],
  output : String,
) -> Unit {
  let counts = plans.map(plan => {
    let mut count = 0
    for i in 0..<plan.program_count() {
      count += plan.program(i).unwrap().descriptor_prefetch_count()
    }
    count
  })
  if counts.iter().any(n => n != 0) {
    assert_eq(
      self.word(0x801002c8UL),
      0x44504631U,
      msg="DPF1 hardware required",
    )
    @fs.write_file(
      output + "/descriptor-prefetch.json",
      (
        {
          "schema": "lunaflux/pblaze3-descriptor-prefetch/v1",
          "capability": "DPF1",
          "planned_per_position": Json(counts),
          "configuration_outside_timed_path": true,
          "weight_layout_unchanged": true,
          "hardware_hits_measured": false,
        } : Json).stringify(indent=2) +
      "\n",
      create_mode=CreateNew,
    )
  }
}
