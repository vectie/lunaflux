///|
/// Pure transport of the model's F32 logit values. No random choice or reference
/// comparison enters this lowering. Invalid selected rows retain a NaN error,
/// never a fabricated greedy result; inactive transport rows are defined zero.
fn sharded_logits_source(
  plan : @precision.TextIoPrecision,
  shard : @parallel.VocabularyShard,
  symbol : String,
) -> String {
  let (vocabulary, _, _, rows, outputs) = plan.geometry()
  let (_, columns) = shard.columns()
  let (_, world) = shard.group()
  let padded = shard.padded_columns()
  if shard.publication() == PackedBf16Logits {
    // Bf16Round has already cleared the low 16 mantissa bits. Use a
    // 32-bit word gather, including a defined high half for odd shards.
    let stride = (padded + 1) / 2
    return (
      $|extern "C" __global__ void \{symbol}_logits16_pack(const int *counts,const int *output_count,const int *selected,const float *logits,unsigned *packed) {
      $| const int row=blockIdx.x,n=output_count[0]; if(row>=\{outputs}) return;
      $| const bool active=n>0&&n<=\{outputs}&&row<n;
      $| const bool valid=active&&counts[3]>0&&counts[3]<=\{rows}&&selected[row]>=0&&selected[row]<counts[3];
      $| for(int pair=threadIdx.x;pair<\{stride};pair+=blockDim.x) {
      $|   unsigned bits=0;
      $|   #pragma unroll
      $|   for(int half=0;half<2;half++) {
      $|     int word=pair*2+half;
      $|     if(active&&word<\{columns}) {
      $|       unsigned v=valid?__float_as_uint(logits[(unsigned long long)row*\{columns}+word]):0x7fc00000U;
      $|       bits|=(v>>16)<<(16*half);
      $|     }
      $|   }
      $|   packed[row*\{stride}+pair]=bits;
      $| }
      $|}
      $|extern "C" __global__ void \{symbol}_logits16_join(const int *output_count,const unsigned *all,float *logits) {
      $| const int row=blockIdx.x,n=output_count[0]; if(n<=0||n>\{outputs}||row>=n) return;
      $| for(int rank=0;rank<\{world};++rank) {
      $|   const int first=(unsigned long long)\{vocabulary}*rank/\{world};
      $|   const int end=(unsigned long long)\{vocabulary}*(rank+1)/\{world};
      $|   for(int word=threadIdx.x;word<end-first;word+=blockDim.x) {
      $|     unsigned bits=all[(rank*\{outputs}+row)*\{stride}+word/2];
      $|     logits[row*\{vocabulary}+first+word]=__uint_as_float((bits>>(16*(word&1)))<<16);
      $|   }
      $| }
      $|}
    )
  }
  (
    $|extern "C" __global__ void \{symbol}_logits_pack(const int *counts,const int *output_count,const int *selected,const float *logits,float *packed) {
    $| const int row=blockIdx.x,n=output_count[0]; if(row>=\{outputs}) return;
    $| const bool active=n>0&&n<=\{outputs}&&row<n;
    $| const bool valid=active&&counts[3]>0&&counts[3]<=\{rows}&&selected[row]>=0&&selected[row]<counts[3];
    $| for(int word=threadIdx.x;word<\{padded};word+=blockDim.x) {
    $|   float value=0.0f;
    $|   if(active&&word<\{columns}) value=valid?logits[(unsigned long long)row*\{columns}+word]:NAN;
    $|   packed[(unsigned long long)row*\{padded}+word]=value;
    $| }
    $|}
    $|extern "C" __global__ void \{symbol}_logits_join(const int *output_count,const float *all,float *logits) {
    $| const int row=blockIdx.x,n=output_count[0]; if(n<=0||n>\{outputs}||row>=n) return;
    $| for(int rank=0;rank<\{world};++rank) {
    $|   const int first=(int)((unsigned long long)\{vocabulary}*rank/\{world});
    $|   const int end=(int)((unsigned long long)\{vocabulary}*(rank+1)/\{world});
    $|   for(int word=threadIdx.x;word<end-first;word+=blockDim.x)
    $|     logits[(unsigned long long)row*\{vocabulary}+first+word]=all[((unsigned long long)rank*\{outputs}+row)*\{padded}+word];
    $| }
    $|}
  )
}
