///|
/// Down projections are unpublished rank-local F32, ordered by route slot.
/// Fold by expert ID, exactly as in the selected-expert kernels. A route
/// applied before the down matrix must not be applied a second time.
pub fn local_moe_f32(
  rows~ : Int32,
  hidden~ : Int32,
  experts~ : Int32,
  selected~ : Int32,
  weight_after_down~ : Bool,
  symbol~ : String,
) -> String {
  let term = if weight_after_down {
    "__fmul_rn(value,weights[job])"
  } else {
    "value"
  }
  // All lanes must participate in the same row. Retain the scalar order
  // for partial warps and for arbitrary top-k plans.
  let ordered = if hidden % 32 == 0 && selected <= 32 && selected > 0 {
    (
      $|#if defined(LF_WARP_JOIN) && __CUDA_ARCH__ >= 800
      $|  if((blockDim.x&31)==0){
      $|    const int lane=threadIdx.x&31;
      $|    int id=lane<\{selected}?ids[base+lane]:\{experts};
      $|    if(id<0 || id>=\{experts}) id=\{experts};
      $|    float folded=0.f;
      $|    // Each route is loaded once. Lowest lane wins duplicate IDs.
      $|    for(int n=0;n<\{selected};++n){
      $|      int best=__reduce_min_sync(0xffffffffu,id);
      $|      if(best==\{experts})break;
      $|      int pick=__ffs(__ballot_sync(0xffffffffu,id==best))-1;
      $|      if(id==best)id=\{experts};
      $|      const unsigned long long job=base+pick;
      $|      const float value=down[job*\{hidden}+cell%\{hidden}];
      $|      folded=__fadd_rn(folded,\{term});
      $|    }
      $|    joined[cell]=__fadd_rn(folded,shared[cell]);
      $|    return;
      $|  }
      $|#endif
    )
  } else {
    ""
  }
  (
    $|extern "C" __global__ void \{symbol}_local_f32(const int *counts,const int *ids,const float *weights,const float *down,const float *shared,float *joined) {
    $|  const int rows=counts[3]; if(rows<=0 || rows>\{rows}) return;
    $|  const unsigned long long cell=(unsigned long long)blockIdx.x*blockDim.x+threadIdx.x;
    $|  if(cell>=(unsigned long long)rows*\{hidden}) return;
    $|  const unsigned long long base=cell/\{hidden}*\{selected};
    $|  \{ordered}
    $|  int previous=-1; float sum=0.0f;
    $|  for(int n=0;n<\{selected};++n) {
    $|    int next=\{experts},slot=-1;
    $|    for(int j=0;j<\{selected};++j) {
    $|      const int id=ids[base+j];
    $|      if(id>previous && id<next){ next=id;slot=j; }
    $|    }
    $|    if(slot<0) break;
    $|    const unsigned long long job=base+slot;
    $|    const float value=down[job*\{hidden}+cell%\{hidden}];
    $|    sum=__fadd_rn(sum,\{term});
    $|    previous=next;
    $|  }
    $|  joined[cell]=__fadd_rn(sum,shared[cell]);
    $|}
    $|extern "C" __global__ void \{symbol}_publish_f32(const int *counts,const float *joined,__nv_bfloat16 *output) {
    $|  const int rows=counts[3]; if(rows<=0 || rows>\{rows}) return;
    $|  const unsigned long long cell=(unsigned long long)blockIdx.x*blockDim.x+threadIdx.x;
    $|  if(cell<(unsigned long long)rows*\{hidden}) output[cell]=__float2bfloat16_rn(joined[cell]);
    $|}
  )
}
