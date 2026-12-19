///|
test "super-op plan validates region span, effect order, and shared-memory budget" {
  let g = @fusion_regions.Graph::new([
    @fusion_regions.Node::new([], observable=false, effect=Ordered),
    @fusion_regions.Node::new([0], observable=false, effect=Pure),
    @fusion_regions.Node::new([1], observable=true, effect=Ordered),
  ])
  let region = @fusion_regions.Region::new(g, start=0, count=3, [2])
  let plan = @fusion_regions.SuperOpPlan::new(
    kind=FusedKdaStep,
    region~,
    contract=SharedTile(12288),
  )
  assert_eq(plan.kind(), @fusion_regions.SuperOpKind::FusedKdaStep)
  assert_eq(plan.eliminated_launches(), 2)
  assert_eq(
    plan.contract(),
    @fusion_regions.RegisterContract::SharedTile(12288),
  )

  try
    @fusion_regions.SuperOpPlan::new(
      kind=FusedHcBoundary,
      region~,
      contract=SharedTile(65536),
    )
  catch {
    _ => ()
  } noraise {
    _ => fail("expected shared-memory budget rejection")
  }
}
