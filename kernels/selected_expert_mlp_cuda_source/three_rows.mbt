///|
/// Preserve the paired decode tree (including separate mul/add rounding).
/// A warp owns one column. All three rows reuse the aligned BF16 weights,
/// and Gate and Up share one activation read without a block barrier.
fn shared_three_rows(
  plan : @precision_ir.ExpertMlpPrecision,
  addresses : Array[String],
  clamp : String,
  product : String,
  down : Bool,
) -> String {
  let (rows, hidden, mid, _, _) = plan.geometry()
  guard rows >= 3 &&
    plan.local_experts().length() == 1 &&
    plan.weights().iter().all(w => w.representation().format() == Bf16) else {
    return ""
  }
  let (n, k, x) = if down {
    (hidden, mid, "activation")
  } else {
    (mid, hidden, "input")
  }
  let planes = if down { [2] } else { [0, 1] }
  let setup = planes.map(p => addresses[p] + " float d\{p}[3]={};").join("\n")
  let weights = planes
    .map(p => {
      (
        $|const unsigned short bits\{p}=reinterpret_cast<const unsigned short *>(w\{p})[col*\{k}ULL+inner];
        $|const float c\{p}=fminf(0x1.fep127f,fmaxf(-0x1.fep127f,__uint_as_float((unsigned)bits\{p}<<16)));
      )
    })
    .join("\n")
  let add = planes
    .map(p => "d\{p}[i]=__fadd_rn(d\{p}[i],__fmul_rn(a,c\{p}));")
    .join("\n")
  let fold = planes
    .map(p => {
      "d\{p}[i]=__fadd_rn(d\{p}[i],__shfl_down_sync(0xffffffffU,d\{p}[i],offset));"
    })
    .join("\n")
  let output = if down {
    "weighted[at]=d2[i];"
  } else {
    (
      $|__nv_bfloat16 gate=__float2bfloat16_rn(d0[i]),up=__float2bfloat16_rn(d1[i]);
      $|\{clamp}
      $|float g=__bfloat162float(gate),product=\{product};
      $|activation[at]=__float2bfloat16_rn(product);
    )
  }
  (
    $|#ifdef LF_SHARED_THREE
    $|#ifdef LF_PAIR_DECODE
    $|if(counts[3]==3 && selected_indices[0]==0 && selected_indices[1]==0 &&
    $|   selected_indices[2]==0 && expert_map[0]==0 && ((uintptr_t)bank&1)==0){
    $| const int lane=threadIdx.x%32,local=0;
    $| for(unsigned long long col=blockIdx.x*4ULL+threadIdx.x/32;col<\{n};col+=gridDim.x*4ULL){
    $|   \{setup}
    $|   #pragma unroll 8
    $|   for(int inner=lane;inner<\{k};inner+=32){
    $|     \{weights}
    $|     #pragma unroll
    $|     for(int i=0;i<3;i++){
    $|       float a=__bfloat162float(\{x}[i*\{k}ULL+inner]);
    $|       \{add}
    $|     }
    $|   }
    $|   #pragma unroll
    $|   for(int offset=16;offset;offset>>=1){
    $|     #pragma unroll
    $|     for(int i=0;i<3;i++){
    $|       \{fold}
    $|     }
    $|   }
    $|   if(lane==0){
    $|     #pragma unroll
    $|     for(int i=0;i<3;i++){
    $|       unsigned long long at=i*\{n}ULL+col;
    $|       \{output}
    $|     }
    $|   }
    $| }
    $| return;
    $|}
    $|#endif
    $|#endif
    $|
  )
}
