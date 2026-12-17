///|
/// Reuse the existing shape classifier and pure scalar fold, without producing
/// cache identities or importing external measurements into numerical legality.
pub fn shape_decode_body(
  inner~ : Int32,
  columns~ : Int32,
  maximum_rows~ : Int32,
  left~ : String,
  right~ : String,
  publish~ : String,
  prepare~ : String = "",
  pair? : (String, String),
  third? : (String, String, String),
  tile_id~ : String = "blockIdx.x",
  tile_count~ : String = "gridDim.x",
) -> String {
  let dispatch = try! @strategy.plan_projection_dispatch(
    @strategy.ProjectionShape::new(
      Dense,
      input_width=inner,
      output_width=columns,
    ),
    maximum_rows,
    @strategy.ProjectionCapabilities::new(subgroup_width=32),
  )
  let reduction : @tile_compiler.ProjectionSingleRowReduction = if dispatch
    .decode()
    .kernel_class() ==
    SubgroupGemv {
    StridedPairwiseDot(32)
  } else {
    OrderedDot
  }
  let fold = @tile_compiler.ProjectionScalarFoldPlan::new(
    extent=inner,
    products=1,
    reduction,
  ).unwrap()
  let (_, _, workers) = fold.geometry()
  fn combine(name : String) -> String {
    fold
    .combination_distances()
    .map(distance => {
      "\{name}=__fadd_rn(\{name},__shfl_down_sync(0xffffffffU,\{name},\{distance}));"
    })
    .join("\n")
  }
  let start = if workers == 1 { "0" } else { "lane" }
  if pair is Some((second, store)) {
    // Each accumulator follows the single-row fold, including the exact
    // shuffle tree. Inner indices stay coalesced across adjacent lanes.
    let (setup, update, finish) = match third {
      Some((when_live, input, output)) =>
        (
          "const bool triple=(\{when_live}); float last=0.0f;",
          "if(triple) last=__fadd_rn(last,__fmul_rn(\{input},coefficient));",
          "if(triple) { \{combine("last")} if(lane==0){ \{output} } }",
        )
      None => ("", "", "")
    }
    return (
      $|const int lane=threadIdx.x%32,warp=threadIdx.x/32;
      $|for(int column=\{tile_id}*4+warp;column<\{columns};column+=\{tile_count}*4) {
      $|  \{prepare}
      $|  float value=0.0f,other=0.0f; \{setup}
      $|  #pragma unroll 4
      $|  for(int inner=\{start};inner<\{inner};inner+=\{workers}) {
      $|    const float coefficient=\{right};
      $|    value=__fadd_rn(value,__fmul_rn(\{left},coefficient));
      $|    other=__fadd_rn(other,__fmul_rn(\{second},coefficient));
      $|    \{update}
      $|  }
      $|  \{finish}
      $|  \{combine("value")}
      $|  \{combine("other")}
      $|  if(lane==0) { { \{publish} } { \{store} } }
      $|}
    )
  }
  (
    $|// Existing projection strategy: decode GEMV; immutable scalar fold.
    $|const int lane=threadIdx.x%32,warp=threadIdx.x/32;
    $|for(int column=\{tile_id}*4+warp;column<\{columns};column+=\{tile_count}*4) {
    $|  \{prepare}
    $|  float value=0.0f;
    $|  for(int inner=\{start};inner<\{inner};inner+=\{workers}) {
    $|    value=__fadd_rn(value,__fmul_rn(\{left},\{right}));
    $|  }
    $|  \{combine("value")}
    $|  if(lane==0) { \{publish} }
    $|}
  )
}
