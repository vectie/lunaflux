///|
fn metadata_prefetch_mode(value : String?) -> UInt32? raise {
  match value {
    None => None
    Some("0") => Some(0U)
    Some("1") => Some(1U)
    Some(_) => fail("PBLAZE3_METADATA_PREFETCH must be 0 or 1")
  }
}

///|
async fn Jtag::configure_metadata_prefetch(
  self : Jtag,
  output : String,
) -> Unit {
  if metadata_prefetch_mode(@env.get_env_var("PBLAZE3_METADATA_PREFETCH"))
    is Some(mode) {
    assert_eq(
      self.word(0x801002c0UL),
      0x4d465031U,
      msg="MFP1 hardware capability required",
    )
    self.set_word(0x801002c4UL, mode)
    assert_eq(self.word(0x801002c4UL), mode, msg="metadata prefetch readback")
    @fs.write_file(
      output + "/metadata-prefetch.json",
      (
        {
          "schema": "lunaflux/pblaze3-metadata-prefetch/v1",
          "capability": "MFP1",
          "enabled": mode == 1U,
          "configuration_outside_timed_path": true,
          "weight_layout_unchanged": true,
        } : Json).stringify(indent=2) +
      "\n",
      create_mode=CreateNew,
    )
  }
}
