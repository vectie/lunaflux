///|
/// High-throughput 128-bit `uint4` vectorized QK + 4-way split-K PV inside the
/// 256-thread CTA across the FULL retained range (`visible <= 2051`, staging in
/// shared memory when `visible <= 512` and streaming L2-cached `scratch` beyond).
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
        $|  const bool aligned16 = !(((uintptr_t)queries | (uintptr_t)keys | (uintptr_t)values | (uintptr_t)output)&15);
        $|  const bool local = blockDim.x==\{workers} && query_count<=3 && visible<=\{limit} && aligned16;
        $|  const bool fast_vec = blockDim.x==\{workers} && aligned16 && visible>0;
        $|  if(fast_vec) {
        $|    if(local) scores=staged_scores;
        $|    for(int i=worker;i<visible;i+=blockDim.x) {
        $|      const int row=retained[i];
        $|      if(local) page_rows[i]=row;
        $|      const auto kbase=((unsigned long long)row*\{heads}+kv_head)*512ULL;
        $|      const auto q4=reinterpret_cast<const uint4*>(queries+qbase);
        $|      const auto k4=reinterpret_cast<const uint4*>(keys+kbase);
        $|      float dot=0.0f;
        $|      #pragma unroll 8
        $|      for(int c=0;c<64;c++){
        $|        const uint4 qv=q4[c], kv=k4[c];
        $|        const auto qp=reinterpret_cast<const __nv_bfloat162*>(&qv);
        $|        const auto kp=reinterpret_cast<const __nv_bfloat162*>(&kv);
        $|        #pragma unroll
        $|        for(int u=0;u<4;++u){
        $|          const float2 product=__fmul2_rn(__bfloat1622float2(qp[u]),__bfloat1622float2(kp[u]));
        $|          dot=__fadd_rn(__fadd_rn(dot,product.x),product.y);
        $|        }
        $|      }
        $|      scores[i]=__fmul_rn(dot,scale);
        $|    }
        $|  } else {
        $|    \{score}
        $|  }
      let pv =
        $|  if(fast_vec) {
        $|    // 4-way split-K across 256 threads: 64 threads x 8 BF16 (uint4) = 512 dims.
        $|    __shared__ float pv_part[4][512];
        $|    const int *row_src = local ? page_rows : retained;
        $|    const int split = worker >> 6, col = worker & 63;
        $|    const int chunk = (visible + 3) >> 2;
        $|    const int begin = split * chunk;
        $|    const int end = (begin + chunk < visible) ? (begin + chunk) : visible;
        $|    float2 s0=make_float2(0.f,0.f), s1=make_float2(0.f,0.f), s2=make_float2(0.f,0.f), s3=make_float2(0.f,0.f);
        $|    #pragma unroll 4
        $|    for(int i=begin;i<end;++i) {
        $|      const auto base=((unsigned long long)row_src[i]*\{heads}+kv_head)*512ULL;
        $|      const uint4 v4=reinterpret_cast<const uint4*>(values+base)[col];
        $|      const auto vp=reinterpret_cast<const __nv_bfloat162*>(&v4);
        $|      const float2 pp=make_float2(scores[i],scores[i]);
        $|      s0=__fadd2_rn(s0,__fmul2_rn(pp,__bfloat1622float2(vp[0])));
        $|      s1=__fadd2_rn(s1,__fmul2_rn(pp,__bfloat1622float2(vp[1])));
        $|      s2=__fadd2_rn(s2,__fmul2_rn(pp,__bfloat1622float2(vp[2])));
        $|      s3=__fadd2_rn(s3,__fmul2_rn(pp,__bfloat1622float2(vp[3])));
        $|    }
        $|    pv_part[split][col*8+0]=s0.x; pv_part[split][col*8+1]=s0.y;
        $|    pv_part[split][col*8+2]=s1.x; pv_part[split][col*8+3]=s1.y;
        $|    pv_part[split][col*8+4]=s2.x; pv_part[split][col*8+5]=s2.y;
        $|    pv_part[split][col*8+6]=s3.x; pv_part[split][col*8+7]=s3.y;
        $|    __syncthreads();
        $|    const int d0 = worker * 2, d1 = d0 + 1;
        $|    const float r0 = __fadd_rn(__fadd_rn(__fadd_rn(pv_part[0][d0], pv_part[1][d0]), pv_part[2][d0]), pv_part[3][d0]);
        $|    const float r1 = __fadd_rn(__fadd_rn(__fadd_rn(pv_part[0][d1], pv_part[1][d1]), pv_part[2][d1]), pv_part[3][d1]);
        $|    reinterpret_cast<__nv_bfloat162*>(output+outbase)[worker]=__float22bfloat162_rn(make_float2(r0,r1));
        $|  } else {
        $|    \{output}
        $|  }
      (dot, pv)
    }
    ChunkedPartitionMerge(chunk_size, merge) => {
      let (partitions, dims) = merge.dimensions()
      let dot =
        $|  const bool aligned = !(((uintptr_t)queries | (uintptr_t)keys | (uintptr_t)values | (uintptr_t)output)&15);
        $|  const bool chunked = blockDim.x==\{workers} && aligned && visible>0;
        $|  if(chunked) {
        $|    for(int i=worker;i<visible;i+=blockDim.x) {
        $|      const int row=retained[i];
        $|      const auto kbase=((unsigned long long)row*\{heads}+kv_head)*512ULL;
        $|      const auto q4=reinterpret_cast<const uint4*>(queries+qbase);
        $|      const auto k4=reinterpret_cast<const uint4*>(keys+kbase);
        $|      float dot=0.0f;
        $|      #pragma unroll 8
        $|      for(int c=0;c<64;c++){
        $|        const uint4 qv=q4[c], kv=k4[c];
        $|        const auto qp=reinterpret_cast<const __nv_bfloat162*>(&qv);
        $|        const auto kp=reinterpret_cast<const __nv_bfloat162*>(&kv);
        $|        #pragma unroll
        $|        for(int u=0;u<4;++u){
        $|          const float2 product=__fmul2_rn(__bfloat1622float2(qp[u]),__bfloat1622float2(kp[u]));
        $|          dot=__fadd_rn(__fadd_rn(dot,product.x),product.y);
        $|        }
        $|      }
        $|      scores[i]=__fmul_rn(dot,scale);
        $|    }
        $|  } else {
        $|    \{score}
        $|  }
      let pv =
        $|  if(chunked) {
        $|    // Ascending-partition 4-way split-K accumulation over chunks of \{chunk_size} (\{partitions} partitions, \{dims} dims).
        $|    __shared__ float pv_part[4][512];
        $|    const int split = worker >> 6, col = worker & 63;
        $|    const int chunk = (visible + 3) >> 2;
        $|    const int begin = split * chunk;
        $|    const int end = (begin + chunk < visible) ? (begin + chunk) : visible;
        $|    float2 s0=make_float2(0.f,0.f), s1=make_float2(0.f,0.f), s2=make_float2(0.f,0.f), s3=make_float2(0.f,0.f);
        $|    for(int base_i=begin;base_i<end;base_i+=\{chunk_size}) {
        $|      const int end_i = (base_i + \{chunk_size} < end) ? (base_i + \{chunk_size}) : end;
        $|      #pragma unroll 4
        $|      for(int i=base_i;i<end_i;++i) {
        $|        const auto vbase=((unsigned long long)retained[i]*\{heads}+kv_head)*512ULL;
        $|        const uint4 v4=reinterpret_cast<const uint4*>(values+vbase)[col];
        $|        const auto vp=reinterpret_cast<const __nv_bfloat162*>(&v4);
        $|        const float2 pp=make_float2(scores[i],scores[i]);
        $|        s0=__fadd2_rn(s0,__fmul2_rn(pp,__bfloat1622float2(vp[0])));
        $|        s1=__fadd2_rn(s1,__fmul2_rn(pp,__bfloat1622float2(vp[1])));
        $|        s2=__fadd2_rn(s2,__fmul2_rn(pp,__bfloat1622float2(vp[2])));
        $|        s3=__fadd2_rn(s3,__fmul2_rn(pp,__bfloat1622float2(vp[3])));
        $|      }
        $|    }
        $|    pv_part[split][col*8+0]=s0.x; pv_part[split][col*8+1]=s0.y;
        $|    pv_part[split][col*8+2]=s1.x; pv_part[split][col*8+3]=s1.y;
        $|    pv_part[split][col*8+4]=s2.x; pv_part[split][col*8+5]=s2.y;
        $|    pv_part[split][col*8+6]=s3.x; pv_part[split][col*8+7]=s3.y;
        $|    __syncthreads();
        $|    const int d0 = worker * 2, d1 = d0 + 1;
        $|    const float r0 = __fadd_rn(__fadd_rn(__fadd_rn(pv_part[0][d0], pv_part[1][d0]), pv_part[2][d0]), pv_part[3][d0]);
        $|    const float r1 = __fadd_rn(__fadd_rn(__fadd_rn(pv_part[0][d1], pv_part[1][d1]), pv_part[2][d1]), pv_part[3][d1]);
        $|    reinterpret_cast<__nv_bfloat162*>(output+outbase)[worker]=__float22bfloat162_rn(make_float2(r0,r1));
        $|  } else {
        $|    \{output}
        $|  }
      (dot, pv)
    }
  }
}
