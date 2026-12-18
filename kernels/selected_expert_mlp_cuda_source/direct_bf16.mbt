///|
/// Decode with two independently accumulated projections. One warp loads
/// 32 contiguous 16-element NVFP4 blocks and one byte of scale per lane.
/// No global activation maximum, packing scratch or FP4 activation round.
/// The grouped BF16 matrix body still owns prefill.
fn direct_bf16_experts(
  plan : @precision_ir.ExpertMlpPrecision,
  addresses : Array[String],
  clamp : String,
  product : String,
  route : String,
) -> (String, String) {
  let (rows, hidden, intermediate, experts, selected) = plan.geometry()
  fn projection(
    first : Int32,
    width : Int32,
    inner : Int32,
    input : String,
    publish : String,
  ) -> String {
    let stages = if first == 0 { [0, 1] } else { [2] }
    let declarations = stages
      .map(p => addresses[p] + " float d\{p}=0.0f;")
      .join("\n")
    let fetch = stages
      .map(p => {
        (
          $|const uint2 u\{p}=((const uint2*)w\{p})[off];
          $|const float s_\{p}=float(((const __nv_fp8_e4m3*)s\{p})[off]);
          $|float acc\{p}=0.0f;
        )
      })
      .join("\n")
    let dots = stages
      .map(p => {
        (
          $|const unsigned bits\{p}=i<4?u\{p}.x:u\{p}.y;
          $|const __half2 v\{p}=__nv_cvt_fp4x2_to_halfraw2((bits\{p}>>(8*(i%4)))&255,__NV_E2M1);
          $|acc\{p}=fmaf(__low2float(v\{p}),x.x,acc\{p});
          $|acc\{p}=fmaf(__high2float(v\{p}),x.y,acc\{p});
        )
      })
      .join("\n")
    let accumulate = stages
      .map(p => "d\{p}=fmaf(s_\{p},acc\{p},d\{p});")
      .join("\n")
    let reduce = stages
      .map(p => {
        "for(int delta=16;delta;delta/=2)d\{p}+=__shfl_down_sync(0xffffffff,d\{p},delta);"
      })
      .join("\n")
    (
      $|if(counts[3]>0&&counts[3]<=\{rows.min(3)}){
      $| for(unsigned long long cell=blockIdx.x*4+threadIdx.x/32;cell<counts[3]*\{selected}ULL*\{width};cell+=gridDim.x*4){
      $|  int job=cell/\{width},out=cell%\{width},lane=threadIdx.x%32;
      $|  int expert=selected_indices[job],local=(expert>=0&&expert<\{experts})?expert_map[expert]:-1;
      $|  if(local>=\{plan.local_experts().length()})local=-1;
      $|  \{declarations}
      $|  const __nv_bfloat16 *src=\{input};
      $|  for(int j=lane;j<\{inner/16};j+=32){
      $|   int off=out*\{inner/16}+j;
      $|   \{fetch}
      $|   #pragma unroll
      $|   for(int i=0;i<8;++i){
      $|    float2 x=__bfloat1622float2(((const __nv_bfloat162*)src)[j*8+i]);
      $|    \{dots}
      $|   }
      $|   \{accumulate}
      $|  }
      $|  \{reduce}
      $|  if(!lane){\{publish}}
      $| }
      $| return;
      $|}
    )
  }
  let gate =
    $|__nv_bfloat16 gate=__float2bfloat16_rn(d0*(*g0)),up=__float2bfloat16_rn(d1*(*g1));
    $|\{clamp}
    $|float g=__bfloat162float(gate),product=\{product};\{route}
    $|activation[cell]=__float2bfloat16_rn(local<0?0.f:product);
  (
    projection(
      0,
      intermediate,
      hidden,
      "input+(job/\{selected})*\{hidden}ULL",
      gate,
    ),
    projection(
      2,
      hidden,
      intermediate,
      "activation+job*\{intermediate}ULL",
      "weighted[cell]=local<0?0.f:d2*(*g2);",
    ),
  )
}
