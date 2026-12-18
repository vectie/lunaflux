///|
fn finish_source(program : @physical.FullVocabularySamplingProgram) -> String {
  let out = StringBuilder()
  for step in program.final_steps() {
    out.write_string(
      match step {
        // Cooperate on reads only. One lane owns the sequential F64 sum.
        // The final barrier also orders status reads on sub-batch rows.
        // The last weight of each tile becomes the exact cumulative
        // mass through that item. Replay starts at the preceding checkpoint
        // and never adds a checkpoint as if it were an individual weight.
        OrderedSoftmax =>
          (
            #|constexpr int tile=32;
            #|double total=0.0;
            #|constexpr int batch=2048;
            #|__shared__ double staged[batch];
            #|#ifdef LF_CDF_BIN
            #|__shared__ double current,increments[batch/tile];
            #|#endif
            #|int start=0;
            #|for(;start+batch<=k;start+=batch) {
            #|  for(int i=threadIdx.x;i<batch;i+=blockDim.x) staged[i]=w[start+i];
            #|  #ifdef LF_CDF_BIN
            #|  if(!threadIdx.x)current=total;
            #|  #endif
            #|  __syncthreads();
            #|  #ifdef LF_CDF_BIN
            #|  // Within one binade round-to-nearest adds an integral number
            #|  // of equal ULPs. Reject halfway cases (parity dependent) and
            #|  // batches that could reach the next binade. Sorted weights
            #|  // are nonnegative, so the first bounds every increment.
            #|  const double bin=__longlong_as_double(__double_as_longlong(current)&0x7ff0000000000000LL);
            #|  const double ulp=bin*0x1p-52;
            #|  if(blockDim.x%tile==0 && bin>=1.0 &&
            #|     __dadd_ru(current,__dmul_ru(batch,__dadd_ru(staged[0],ulp)))<bin+bin){
            #|    bool tie=false;
            #|    for(int i=threadIdx.x;i<batch;i+=blockDim.x){
            #|      double delta=__dadd_rn(bin,staged[i])-bin;
            #|      tie|=fabs(delta-staged[i])==ulp*0.5;
            #|      for(int d=tile/2;d>0;d/=2)delta+=__shfl_down_sync(0xffffffffu,delta,d);
            #|      if(!(i%tile))increments[i/tile]=delta;
            #|    }
            #|    if(!__syncthreads_or(tie)){
            #|      if(!threadIdx.x){
            #|        #pragma unroll 8
            #|        for(int i=0;i<batch/tile;i++){
            #|          total=__dadd_rn(total,increments[i]);
            #|          w[start+(i+1)*tile-1]=total;
            #|        }
            #|      }
            #|      __syncthreads();
            #|      continue;
            #|    }
            #|  }
            #|  #endif
            #|  if(threadIdx.x==0) {
            #|    #pragma unroll 1
            #|    for(int i=0;i<batch;i+=tile) {
            #|      #pragma unroll
            #|      for(int j=0;j<tile;++j) total=__dadd_rn(total,staged[i+j]);
            #|      w[start+i+tile-1]=total;
            #|    }
            #|  }
            #|  __syncthreads();
            #|}
            #|__syncthreads();
            #|if(threadIdx.x!=0) return;
            #|for(; start+tile<=k; start+=tile) {
            #|  #pragma unroll
            #|  for(int j=0;j<tile;++j) total=__dadd_rn(total,w[start+j]);
            #|  w[start+tile-1]=total;
            #|}
            #|if(start<k) {
            #|  for(int j=start;j<k;++j) total=__dadd_rn(total,w[j]);
            #|  w[k-1]=total;
            #|}
            #|auto locate=[&](double threshold,bool strict,double &prefix) {
            #|  int lo=0,hi=(k-1)/tile;
            #|  while(lo<hi) {
            #|    int mid=lo+(hi-lo)/2;
            #|    double end=w[(mid+1)*tile-1];
            #|    if(strict ? end<=threshold : end<threshold) lo=mid+1;
            #|    else hi=mid;
            #|  }
            #|  int first=lo*tile,last=min(first+tile,k)-1;
            #|  prefix=first==0?0.0:w[first-1];
            #|  for(int j=first;j<last;++j) {
            #|    prefix=__dadd_rn(prefix,w[j]);
            #|    if(strict ? prefix>threshold : prefix>=threshold) return j;
            #|  }
            #|  prefix=w[last];
            #|  return last;
            #|};
          ) +
          "\n"
        RequireFiniteMass =>
          "if(!(total>0.0) || !isfinite(total)){results[2*r]=-1;results[2*r+1]=-3;return;}\n"
        // Lower bound for the nucleus. Even an underflowed threshold
        // keeps the first candidate.
        MinimalProbabilityPrefix =>
          "double prefix=total;int retained=k;if(p.flags&2)retained=locate(p.top_p*total,false,prefix)+1;\n"
        SumRetainedMass => "double mass=prefix;\n"
        CounterDraw =>
          "double unit=(double)(counter(p.seed,p.sample_index)>>11)*1.1102230246251565e-16;double target=unit*mass;\n"
        // Strict upper bound for the draw. Preserve the original fallback
        // to the last retained item if multiplication rounds to the mass.
        OrderedInverseCdf =>
          "double unused;int chosen=target<mass?locate(target,true,unused):retained-1;\n"
        PublishSample => "results[2*r]=c[chosen].token;results[2*r+1]=-1;\n"
      },
    )
  }
  out.to_string()
}
