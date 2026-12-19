///|
test "unique recipes and identical lowering for whole and independent units" {
  let ids : Map[String, Bool] = Map([])
  let recipes : Map[String, Bool] = Map([])
  let catalog = @glm_tp2_aot.catalog()
  assert_eq(catalog.length(), 256)
  for p in catalog {
    let full = p.defines(Whole)
    let parts = p.defines(Body) + p.defines(Dsa) + p.defines(Kda)
    assert_eq(parts.length(), full.length())
    for flag in full {
      assert_eq(parts.filter(s => s == flag).length(), 1)
    }
    assert_true(!ids.contains(p.name()))
    ids[p.name()] = true
    assert_true(!recipes.contains(full.join(" ")))
    recipes[full.join(" ")] = true
    assert_eq(@glm_tp2_aot.Plan::parse(p.name()).defines(Whole), full)
    let axes : Array[@glm_tp2_aot.Axis] = [
      Scores,
      Output,
      Experts,
      Prefill,
      Partial,
      Connections,
      StageAttention,
      PairArithmetic,
    ]
    for axis in axes {
      let alt = p.alternate(axis)
      assert_true(alt.name() != p.name())
      assert_eq(alt.alternate(axis).name(), p.name())
    }
    assert_true(p.dsa_lowering().dense_retain())
    assert_eq(p.kda_lowering().packer_symbol("kda"), "kda_pack")
  }
  assert_eq(
    @glm_tp2_aot.Plan::frozen().expert_layout_tag(),
    @glm_tp2_aot.ExpertLayoutTag::InterleavedK32,
  )
  assert_eq(
    @glm_tp2_aot.Plan::frozen().alternate(Experts).expert_layout_tag(),
    @glm_tp2_aot.ExpertLayoutTag::StripedSectorDownPairsK32,
  )
  try @glm_tp2_aot.Plan::parse("packed-serial-masked -use_fast_math") catch {
    _ => ()
  } noraise {
    _ => fail("open recipe")
  }
}
