///|
/// Shared bounded expert-row permutation. The effect is represented by the
/// grouping plan and stored alongside products, never a token-path allocation.
fn grouping_kernel(
  symbol : String,
  rows : Int32,
  selected : Int32,
  metadata : Int64,
) -> String raise {
  let jobs = rows * selected
  let assignment = @matrix.ExpertGroupingPlan::new(
    maximum_rows=rows,
    selected_experts=selected,
  ).stable_assignment()
  // The private backend bounds local storage; larger capacities retain the
  // existing implementation. All decisions depend only on immutable geometry.
  if assignment.scratch_elements() <= 3072 {
    return parallel_grouping_kernel(
      symbol, rows, selected, metadata, assignment,
    )
  }
  (
    $|extern "C" __global__ void \{symbol}(const int *counts,const int *indices,__nv_bfloat16 *activation) {
    $|  int *meta=(int *)((unsigned char *)activation+\{metadata}ULL);
    $|  for(int i=threadIdx.x;i<\{1+jobs*17};i+=128) meta[i]=-1;
    $|  __syncthreads(); if(threadIdx.x!=0) return;
    $|  meta[0]=0; int rows=counts[3];if(rows<=0||rows>\{rows}) return;
    $|  int live=rows*\{selected},groups=0;
    $|  for(int first=0;first<live;++first) {
    $|    int expert=indices[first];bool seen=false;
    $|    for(int j=0;j<first;++j) if(indices[j]==expert) {seen=true;break;}
    $|    if(seen) continue;int matched=0;
    $|    for(int j=first;j<live;++j) if(indices[j]==expert) {
    $|      int group=groups+matched/16;meta[1+group]=expert;meta[1+\{jobs}+group*16+matched%16]=j;++matched;
    $|    } groups+=(matched+15)/16;
    $|  } meta[0]=groups;
    $|}
  )
}

///|
fn parallel_grouping_kernel(
  symbol : String,
  rows : Int32,
  selected : Int32,
  metadata : Int64,
  assignment : @matrix.StableAssignmentPlan,
) -> String {
  let jobs = assignment.capacity()
  let tile_rows = assignment.rows_per_group()
  // Decode usually fits in a warp. Group equal expert ids in register
  // space and prefix-count leaders in original job order. All lanes in
  // the first warp take the same path, including inactive padding.
  let compact = if selected <= tile_rows && jobs >= 1 {
    (
      $|  #if __CUDA_ARCH__ >= 700
      $|  if(live>0 && live<=32) {
      $|    __syncthreads();
      $|    if(threadIdx.x<32) {
      $|      const unsigned lane=threadIdx.x, bit=1u<<lane;
      $|      const unsigned valid=__ballot_sync(0xffffffffu,lane<live);
      $|      const int expert=lane<live?indices[lane]:0;
      $|      const unsigned same=__match_any_sync(0xffffffffu,expert)&valid;
      $|      const unsigned leaders=__ballot_sync(0xffffffffu,lane<live && !(same&(bit-1)));
      $|      const bool fits=__all_sync(0xffffffffu,lane>=live || __popc(same)<=\{tile_rows});
      $|      if(lane==0)meta[0]=fits?__popc(leaders):-1;
      $|      if(fits && lane<live){
      $|        const unsigned first=same&-same;
      $|        const int group=__popc(leaders&(first-1)),rank=__popc(same&(bit-1));
      $|        if(rank==0)meta[1+group]=expert;
      $|        meta[1+\{jobs}+group*\{tile_rows}+rank]=lane;
      $|      }
      $|    }
      $|    __syncthreads();
      $|    if(meta[0]>=0)return;
      $|  }
      $|  #endif
    )
  } else {
    ""
  }
  (
    $|extern "C" __global__ void \{symbol}(const int *counts,const int *indices,__nv_bfloat16 *activation) {
    $|  int *meta=(int *)((unsigned char *)activation+\{metadata}ULL);
    $|  __shared__ int first[\{jobs}],ordinal[\{jobs}],offset[\{jobs}];
    $|  int rows=counts[3],live=rows>0&&rows<=\{rows}?rows*\{selected}:0;
    $|#ifdef LF_LIVE_GROUPS
    $|  // Every group owns at least one live pick. Both consumers stop at
    $|  // meta[0], and each leader publishes its id. Only pad reachable jobs.
    $|  for(int i=threadIdx.x;i<live*\{tile_rows};i+=128) meta[1+\{jobs}+i]=-1;
    $|#else
    $|  for(int i=threadIdx.x;i<\{1+jobs*17};i+=128) meta[i]=-1;
    $|#endif
    $|  \{compact}
    $|#ifdef LF_PROMPT_BALLOT
    $|  // Prefill: scan 32 picks at once. Keep first occurrence order and
    $|  // padded 16-slot tiles, including repeated picks within a row.
    $|  if(live>32){
    $|   int lane=threadIdx.x%32;
    $|   for(int job=threadIdx.x/32;job<live;job+=4){
    $|    int expert=indices[job],leader=job,rank=0,total=0;
    $|    for(int base=0;base<live;base+=32){
    $|     int p=base+lane;
    $|     bool hit=p<live && indices[p]==expert;
    $|     unsigned mask=__ballot_sync(0xffffffffu,hit);
    $|     if(mask && !total)leader=base+__ffs(mask)-1;
    $|     rank+=__popc(__ballot_sync(0xffffffffu,hit && p<job));
    $|     total+=__popc(mask);
    $|    }
    $|    if(!lane){
    $|     first[job]=leader;ordinal[job]=rank;
    $|     offset[job]=leader==job?(total+\{tile_rows-1})/\{tile_rows}:0;
    $|    }
    $|   }
    $|  }else
    $|#endif
    $|  for(int job=threadIdx.x;job<live;job+=128) {
    $|    int expert=indices[job],leader=job,rank=0,total=0;
    $|    for(int other=0;other<live;++other) if(indices[other]==expert) {
    $|      if(other<leader) leader=other;if(other<job) ++rank;++total;
    $|    }
    $|    first[job]=leader;ordinal[job]=rank;
    $|    offset[job]=leader==job?(total+\{tile_rows-1})/\{tile_rows}:0;
    $|  }
    $|  __syncthreads();
    $|  if(threadIdx.x==0) {
    $|    int groups=0;for(int job=0;job<live;++job) {int count=offset[job];offset[job]=groups;groups+=count;}meta[0]=groups;
    $|  }
    $|  __syncthreads();
    $|  for(int job=threadIdx.x;job<live;job+=128) {
    $|    int rank=ordinal[job],group=offset[first[job]]+rank/\{tile_rows};
    $|    if(rank%\{tile_rows}==0) meta[1+group]=indices[job];
    $|    meta[1+\{jobs}+group*\{tile_rows}+rank%\{tile_rows}]=job;
    $|  }
    $|}
  )
}
