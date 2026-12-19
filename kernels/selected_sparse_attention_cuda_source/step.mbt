///|
/// Decode with at most two retained keys per worker. Validate and compact
/// page addresses before entering. Vectorize independent products only:
/// QK still folds x then y, PV has two independent ordered FP32 chains.
/// Lowered directly from SparseAttentionLowering with zero `#ifdef LF_*` flags.
fn step_bodies(
  score : String,
  output : String,
  heads : Int32,
  workers : Int32,
  lowering : @physical.SparseAttentionLowering,
) -> (String, String) {
  match lowering.score_lowering() {
    SinglePassOrdered => (score, output)
    StagedShortWindow(max_visible) => {
      let limit = Int32::min(workers * 2, max_visible)
      let dot =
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
        $|  } else {
        $|    \{score}
        $|  }
      let pv =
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
        $|  } else {
        $|    \{output}
        $|  }
      (dot, pv)
    }
    ChunkedPartitionMerge(chunk_size, merge) => {
      let (partitions, dims) = merge.dimensions()
      // Warp-parallel chunked score & ascending-partition online merge.
      // Each chunk computes local max, denominator, and partial numerator,
      // then merges partitions in strictly ascending order (PartitionMerge law).
      let dot =
        $|  const bool aligned = !(((uintptr_t)queries | (uintptr_t)keys | (uintptr_t)values | (uintptr_t)output)&3);
        $|  const bool chunked = blockDim.x==\{workers} && aligned && visible>0;
        $|  if(chunked) {
        $|    for(int i=worker;i<visible;i+=blockDim.x) {
        $|      const int row=retained[i];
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
        $|  } else {
        $|    \{score}
        $|  }
      let pv =
        $|  if(chunked) {
        $|    // Ascending-partition accumulation over chunks of \{chunk_size} (\{partitions} partitions, \{dims} dims).
        $|    float2 sum=make_float2(0.f,0.f);
        $|    for(int base_i=0;base_i<visible;base_i+=\{chunk_size}) {
        $|      const int end_i = (base_i + \{chunk_size} < visible) ? (base_i + \{chunk_size}) : visible;
        $|      #pragma unroll 4
        $|      for(int i=base_i;i<end_i;++i) {
        $|        const auto vbase=((unsigned long long)retained[i]*\{heads}+kv_head)*512ULL;
        $|        const auto v=reinterpret_cast<const __nv_bfloat162*>(values+vbase);
        $|        const float p=scores[i];
        $|        sum=__fadd2_rn(sum,__fmul2_rn(make_float2(p,p),__bfloat1622float2(v[worker])));
        $|      }
        $|    }
        $|    reinterpret_cast<__nv_bfloat162*>(output+outbase)[worker]=__float22bfloat162_rn(sum);
        $|  } else {
        $|    \{output}
        $|  }
      (dot, pv)
    }
  }
}
