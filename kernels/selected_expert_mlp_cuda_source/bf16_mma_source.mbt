///|
fn bf16_mma_source(
  plan : @precision_ir.ExpertMlpPrecision,
  symbol : String,
  grouping : @matrix.ExpertGroupingPlan,
) -> PackedExpertMlpCudaSource raise {
  let (rows, hidden, mid, experts, selected) = plan.geometry()
  let jobs = grouping.maximum_groups()
  guard plan.activation_quantization() is None &&
    plan.scaled_dot_law() == DecodeOperandsFloat32 &&
    plan.dot_law() == MatrixFloat32 &&
    plan.down_publication() == ReduceFloat32BeforeRound &&
    plan.routing_placement() != BeforeDownInputRound &&
    jobs.to_int64() == rows.to_int64() * selected.to_int64() &&
    hidden % 32 == 0 &&
    mid % 32 == 0 &&
    plan.expert_stride() <= 2147483647L else {
    raise @precision_ir.PrecisionPlanError::NoImplementation
  }
  let step = plan.weight_offsets()[1]
  let stride = plan.expert_stride()
  let meta = (plan.workspace_bytes().0 + 3L) / 4L * 4L
  fn expr(
    op : @precision_ir.ExpertExpression,
    inputs : ArrayView[String],
  ) -> String raise {
    @luna_cuda_precision.scalar_expression(plan.expression(op), inputs)
  }
  let clamp = match plan.clamp() {
    None => ""
    Some(limit) => {
      let c = @luna_cuda_pointwise_aot.canonical_cuda_float_literal(limit)
      "gate=\{expr(ClampGate,["gate",c])};up=\{expr(ClampUp,["up",c])};"
    }
  }
  let combine = expr(CombineUpdate, [
    "sum",
    expr(DownPublish, [
      "weighted[(row*\{selected}ULL+slot)*\{hidden}+col]",
      "mix[row*\{selected}+slot]",
    ]),
  ])
  let gate =
    $|#ifdef LF_K32_INTERLEAVE
    $|__nv_bfloat16 gate=__float2bfloat16_rn(d[0][j][i]*(*((const float*)(w+\{2L*step-32L}ULL))));
    $|#else
    $|__nv_bfloat16 gate=__float2bfloat16_rn(d[0][j][i]*(*((const float*)(w+\{step-16L}ULL))));
    $|#endif
    $|#ifdef LF_SECTOR_BANK
    $|__nv_bfloat16 up=__float2bfloat16_rn(d[1][j][i]*(*((const float*)(w+\{2L*step-28L}ULL))));
    $|#else
    $|__nv_bfloat16 up=__float2bfloat16_rn(d[1][j][i]*(*((const float*)(w+\{2L*step-16L}ULL))));
    $|#endif
    $|\{clamp}
    $|float g=__bfloat162float(gate);
    $|activation[at]=__float2bfloat16_rn(local<0?0.f:\{expr(Product,["g","up"])});
  fn body(down : Bool) -> String {
    let k = if down { mid } else { hidden }
    let n = if down { hidden } else { mid }
    let skip = if down { 1 } else { selected }
    let m = if down { 1 } else { 2 }
    let publish = if down {
      (
        $|#ifdef LF_SECTOR_BANK
        $|weighted[at]=local<0?0.f:d[0][j][i]*(*(const float*)(w-24));
        $|#else
        $|weighted[at]=local<0?0.f:d[0][j][i]*(*((const float*)(w+\{step-16L}ULL)));
        $|#endif
      )
    } else {
      gate
    }
    (
      $|const int *meta=(const int*)((const unsigned char*)activation+\{meta}ULL);
      $|int lane=threadIdx.x%32,g=lane/4,t=lane%4;
      $|#if defined(LF_CTA_WAVES) && \{n/32}%4==0
      $|// Keep a four-record stripe on one CTA even in the last wave.
      $|const unsigned stripes=meta[0]*\{n/128}u;
      $|if(!stripes)return;
      $|const unsigned waves=(stripes+gridDim.x-1)/gridDim.x;
      $|const unsigned pitch=(stripes+waves-1)/waves;
      $|if(blockIdx.x>=pitch)return;
      $|for(unsigned unit=blockIdx.x*4+threadIdx.x/32;unit<stripes*4;unit+=pitch*4){
      $|#elif defined(LF_EVEN_WAVES)
      $|// Keep the same wave count but avoid a nearly empty last wave.
      $|const unsigned long long units=meta[0]*\{n/32}ULL;
      $|if(!units)return;
      $|const unsigned capacity=gridDim.x*4;
      $|const unsigned waves=(units+capacity-1)/capacity;
      $|const unsigned pitch=(units+waves-1)/waves;
      $|const unsigned warp=blockIdx.x*4+threadIdx.x/32;
      $|if(warp>=pitch)return;
      $|for(unsigned long long unit=warp;unit<units;unit+=pitch){
      $|#else
      $|for(unsigned long long unit=blockIdx.x*4+threadIdx.x/32;unit<meta[0]*\{n/32}ULL;unit+=gridDim.x*4){
      $|#endif
      $|#ifdef LF_BALANCED_TILES
      $| // Deal one contiguous CTA-sized stripe to each group in turn.
      $| // Both ranks see the same groups, even on the last partial wave.
      $| constexpr int stripe=(\{n/32}%4==0)?4:1;
      $| unsigned wave=unsigned(unit/stripe);
      $| int group=wave%unsigned(meta[0]),tile=wave/unsigned(meta[0])*stripe+unit%stripe;
      $|#else
      $| int group=unit/\{n/32},tile=unit%\{n/32};
      $|#endif
      $| int e=meta[1+group],local=e>=0&&e<\{experts}?expert_map[e]:-1;
      $| if(local>=\{plan.local_experts().length()})local=-1;
      $| const unsigned char *w=bank+(local<0?0:local)*\{stride}ULL+\{if down {2L*step} else {0L}}ULL;
      $|#ifdef LF_SECTOR_BANK
      $| w+=((uintptr_t)w&16);
      $|#endif
      $| const int *ids=meta+1+\{jobs}+group*16;
      $|#ifdef LF_PROMPT_LOCAL
      $| // Every lane in the warp owns one output column. Remote slots
      $| // must still publish zero to prevent stale workspace reads.
      $| if(local<0) {
      $|  for(int r=0;r<16 && ids[r]>=0;r++){
      $|   unsigned long long at=ids[r]*\{n}ULL+tile*32+lane;
      $|   \{if down {"weighted[at]=0.f;"} else {"activation[at]=__float2bfloat16_rn(0.f);"}}
      $|  }
      $|  continue;
      $| }
      $|#endif
      $|#if defined(LF_EXPERT_TRANSPOSE) || (defined(LF_GATE_TRANSPOSE) && \{m} == 2) || (defined(LF_DOWN_PAIRS) && \{m} == 1) || (defined(LF_PROMPT_LOCAL) && defined(LF_GATE_TRANSPOSE) && \{m} == 1)
      $| // Groups are dense and -1 padded. This check is warp uniform, including
      $| // repeated experts within a row. Larger groups keep the full 16-row path.
      $| // Only prefill opts into the transposed Down path on the
      $| // original scale layout. Leave the narrow decode schedule intact.
      $|#if defined(LF_PROMPT_LOCAL) && !defined(LF_DOWN_PAIRS) && !defined(LF_EXPERT_TRANSPOSE) && \{m} == 1
      $| if(counts[3]>3 && ids[8]<0){
      $|#else
      $| if(ids[8]<0){
      $|#endif
      $|  float d[\{m}][4][2]={};
      $|  int row=ids[g];
      $|  lf_narrow_dot<\{m},\{k},\{step}>(\{if down {"activation"} else {"input"}},w,row<0?-1:row/\{skip},tile,d);
      $|  #pragma unroll
      $|  for(int i=0;i<2;i++){
      $|   int job=ids[t*2+i];if(job<0)continue;
      $|   #pragma unroll
      $|   for(int j=0;j<4;j++){
      $|    unsigned long long at=job*\{n}ULL+tile*32+j*8+g;
      $|    \{publish}
      $|   }
      $|  }
      $|  continue;
      $| }
      $|#endif
      $| int a=ids[g],b=ids[g+8];
      $| float d[\{m}][4][4]={};
      $|#if defined(LF_LOW_DOWN) && \{m} == 1
      $| // Dense job order makes this uniform across the warp. Skip the upper
      $| // MMA outputs only when no lane can subsequently publish them.
      $| if(ids[8]<0)
      $|  lf_tile_dot<1,\{k},\{step},true>(activation,w,a,-1,tile,d);
      $| else
      $|#endif
      $| lf_tile_dot<\{m},\{k},\{step}>(\{if down {"activation"} else {"input"}},w,a<0?-1:a/\{skip},b<0?-1:b/\{skip},tile,d);
      $| #pragma unroll
      $| for(int j=0;j<4;j++){
      $|  #pragma unroll
      $|  for(int i=0;i<4;i++){
      $|   int job=i<2?a:b;if(job<0)continue;
      $|   unsigned long long at=job*\{n}ULL+tile*32+j*8+t*2+(i&1);
      $|   \{publish}
      $|  }
      $| }
      $|}
    )
  }
  let text = bf16_mma_helpers() +
    "\n" +
    bf16_mma_bank(plan, symbol) +
    "\n" +
    grouping_kernel(symbol + "_group", rows, selected, meta) +
    (
      $|
      $|#ifdef LF_RESIDENT_GRID
      $|extern "C" {
      $| __device__ unsigned char lf_grid_\{symbol}_gate_up;
      $| __device__ unsigned char lf_grid_\{symbol}_down;
      $|}
      $|#endif
      $|extern "C" __global__ void \{symbol}_gate_up(const int*,const __nv_bfloat16 *input,const int*,const int *expert_map,const unsigned char *bank,__nv_bfloat16 *activation){
      $|\{body(false)}
      $|}
      $|extern "C" __global__ void \{symbol}_down(const int *counts,const __nv_bfloat16 *activation,const int*,const float*,const int *expert_map,const unsigned char *bank,float *weighted){
      $|\{body(true)}
      $|}
      $|extern "C" __global__ void \{symbol}_combine(const int *counts,const int *indices,const float *weighted,float *out,const float *mix){
      $| unsigned long long at=blockIdx.x*256ULL+threadIdx.x;
      $| if(counts[3]<=0||counts[3]>\{rows}||at>=counts[3]*\{hidden}ULL)return;
      $| int row=at/\{hidden},col=at%\{hidden},prev=-1;float sum=0.f;
      $| int rid[\{selected}];
      $| #pragma unroll
      $| for(int j=0;j<\{selected};j++)rid[j]=__ldg(indices+row*\{selected}+j);
      $| #pragma unroll
      $| for(int i=0;i<\{selected};i++){
      $|  int best=\{experts},slot=-1;
      $|  #pragma unroll
      $|  for(int j=0;j<\{selected};j++){int id=rid[j];if(id>prev&&id<best){best=id;slot=j;}}
      $|  if(slot<0)break;sum=\{combine};prev=best;
      $| }
      $| out[at]=sum;
      $|}
    )
  let cap = (rows.to_int64() * hidden.to_int64() + 255L) / 256L
  guard cap <= 2147483647L else {
    raise @precision_ir.PrecisionPlanError::ArithmeticOverflow
  }
  {
    plan,
    packed_rows: None,
    quantization_workspace: plan.quantized_workspace_bytes(),
    bank_preparation: Some(symbol + "_prepare_bank"),
    source: @utf8.encode(text),
    symbols: ReadOnlyArray::from_array([
      symbol + "_group",
      symbol + "_gate_up",
      symbol + "_down",
      symbol + "_combine",
    ]),
    launches: ReadOnlyArray::from_array([
      (1, 128),
      (256, 128),
      (256, 128),
      (cap.to_int(), 256),
    ]),
  }
}
