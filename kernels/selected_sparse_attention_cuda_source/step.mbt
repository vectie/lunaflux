///|
/// Decode with at most two retained keys per worker. Validate and compact
/// page addresses before entering. Vectorize independent products only:
/// QK still folds x then y, PV has two independent ordered FP32 chains.
fn step_bodies(
  score : String,
  output : String,
  heads : Int32,
  workers : Int32,
) -> (String, String) {
  let limit = workers * 2
  let dot =
    $|#if defined(LF_STAGE_SPARSE) && __CUDA_ARCH__ >= 1000
    $|  __shared__ int page_rows[\{limit}];
    $|  __shared__ float staged_scores[\{limit}];
    $|  const bool local = blockDim.x==\{workers} && query_count<=3 && visible<=\{limit} &&
    $|    !(((uintptr_t)queries | (uintptr_t)keys | (uintptr_t)values | (uintptr_t)output)&3);
    $|  if(local) {
    $|    scores=staged_scores;
    $|    for(int i=worker;i<visible;i+=blockDim.x) {
    $|      const int row=retained[i];
    $|      page_rows[i]=row;
    $|      const auto kbase=((unsigned long long)row*\{heads}+kv_head)*512ULL;
    $|      const auto q=reinterpret_cast<const __nv_bfloat162*>(queries+qbase);
    $|      const auto k=reinterpret_cast<const __nv_bfloat162*>(keys+kbase);
    $|      float dot=0.0f;
    $|      #pragma unroll 8
    $|      for(int c=0;c<256;c++){
    $|        const float2 product=__fmul2_rn(__bfloat1622float2(q[c]),__bfloat1622float2(k[c]));
    $|        dot=__fadd_rn(__fadd_rn(dot,product.x),product.y);
    $|      }
    $|      scores[i]=__fmul_rn(dot,scale);
    $|    }
    $|  } else
    $|#endif
    $|  { \{score} }
  let pv =
    $|#if defined(LF_STAGE_SPARSE) && __CUDA_ARCH__ >= 1000
    $|  if(local) {
    $|    float2 sum=make_float2(0.f,0.f);
    $|    #pragma unroll 4
    $|    for(int i=0;i<visible;++i) {
    $|      const auto base=((unsigned long long)page_rows[i]*\{heads}+kv_head)*512ULL;
    $|      const auto v=reinterpret_cast<const __nv_bfloat162*>(values+base);
    $|      const float p=scores[i];
    $|      sum=__fadd2_rn(sum,__fmul2_rn(make_float2(p,p),__bfloat1622float2(v[worker])));
    $|    }
    $|    reinterpret_cast<__nv_bfloat162*>(output+outbase)[worker]=__float22bfloat162_rn(sum);
    $|  } else
    $|#endif
    $|  { \{output} }
  (dot, pv)
}
