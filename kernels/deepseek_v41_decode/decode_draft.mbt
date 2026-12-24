///|
/// Pure MoonBit AOT CUDA codegen for DSpark & L2 prefetch optimizations:
/// 1. FP8 Markov head (`pack_markov_fp8`, `markov_bias_fp8_{0..4}`):
///    The first row scores every word, the other four use draft_nominate.
/// 2. Device-side DSpark staging, greedy acceptance, and position update
///    (`ds_stage_rows`, `ds_accept_rows`, `positions_dev`) for GPU-resident rounds.
/// 3. Side-stream paced L2 weight prefetcher (`l2_prefetch_paced`) for GB10's 24 MB L2.
fn decode_draft() -> String {
  let sb = StringBuilder()
  let head =
    $|// Startup one-shot kernel: pack markov_w2 [64640, 256] __half -> E4M3 uint8 + FP32 row scale.
    $|OP pack_markov_fp8(const __half* w2,unsigned char* w2_u8,float* w2_scale){
    $|  int word=blockIdx.x;
    $|  if(word>=64640)return;
    $|  int i=threadIdx.x;
    $|  // Host upload transposes tiles of 32 rows of 32 half8 vectors.
    $|  // Form 16 byte vectors at the same lane for coalesced FP8 reads.
    $|  int tile=(word>>5)*8192, lane=word&31;
    $|  int src=tile+((i>>3)*32+lane)*8+(i&7);
    $|  float v=float(__ldg(w2+src)), amax=fabsf(v);
    $|  for(int d=16;d;d>>=1)amax=fmaxf(amax,__shfl_xor_sync(0xffffffff,amax,d));
    $|  __shared__ float sm[8];
    $|  if(!(i&31))sm[i>>5]=amax;
    $|  __syncthreads();
    $|  amax=sm[i&7];
    $|  for(int d=4;d;d>>=1)amax=fmaxf(amax,__shfl_xor_sync(0xffffffff,amax,d));
    $|  amax=fmaxf(amax,1.e-6f);
    $|  if(!i)w2_scale[word]=amax/448.f;
    $|  w2_u8[tile+((i>>4)*32+lane)*16+(i&15)]=f32_to_e4m3(v*(448.f/amax));
    $|}
    $|// Correct only the same draft words as the tiled FP16 path.
    $|template<int R>
    $|__device__ __forceinline__ void markov_bias_fp8_impl(
    $|    const int* mtp_ids,const B* w1,const unsigned char* w2_u8,const float* w2_scale,B* head_out,const int* shortlist){
    $|  __shared__ float emb[256];
    $|  int tok=mtp_ids[R];
    $|  for(int i=threadIdx.x;i<256;i+=blockDim.x)
    $|    emb[i]=(tok>=0&&tok<129280)?float(__ldg(w1+(long long)tok*256+i)):0.f;
    $|  __syncthreads();
    $|  int j=blockIdx.x*blockDim.x+threadIdx.x;
    $|  if(j>=(R==0?64640:4040))return;
    $|  int word=j;
    $|  if constexpr(R>0)word=shortlist[(R-1)*4040+j];
    $|  const uint4* wv=reinterpret_cast<const uint4*>(w2_u8)+(word/32)*512+(word&31);
    $|  float sum=0.f;
    $|  #pragma unroll 4
    $|  for(int i=0;i<16;i++){
    $|    uint4 wb=__ldg(wv+32*i);
    $|    const unsigned char* wp=reinterpret_cast<const unsigned char*>(&wb);
    $|    int base=i*16;
    $|    #pragma unroll
    $|    for(int q=0;q<16;q++)sum=fmaf(emb[base+q],e4m3_to_f32(wp[q]),sum);
    $|  }
    $|  sum*=__ldg(w2_scale+word);
    $|  B* dst=head_out+(long long)R*64640+word;
    $|  *dst=B(float(*dst)+sum);
    $|}
    $|// Device-side DSpark staging: pack [seed, draft_1..draft_k] + positions into token metadata on GPU.
    $|OP ds_stage_rows(const int* mtp_ids,const int* base_pos,int* tok_out,int rank_tag){
    $|  int i=threadIdx.x;
    $|  if(i>=6)return;
    $|  int pos=base_pos[0];
    $|  int rows=base_pos[1];
    $|  if(i<rows){
    $|    int id=mtp_ids[i];
    $|    tok_out[i*4+0]=id|(rank_tag<<20);
    $|    tok_out[i*4+1]=pos+i;
    $|    tok_out[i*4+2]=0;
    $|    tok_out[i*4+3]=rows;
    $|  }
    $|}
    $|// Device-side greedy speculative acceptance: compare target `chosen` against proposed `mtp_ids`.
    $|// Writes accepted count (1..rows) to `accept_out[0]` and next seed token to `accept_out[1]`.
    $|OP ds_accept_rows(const int* proposed,const int* chosen,int* accept_out,int rows){
    $|  if(threadIdx.x)return;
    $|  int n=1;
    $|  int next_tok=chosen[0];
    $|  for(int i=0;i+1<rows;i++){
    $|    if(chosen[i]==proposed[i+1] && chosen[i]!=1){
    $|      n=i+2;
    $|      next_tok=chosen[i+1];
    $|    }else{
    $|      break;
    $|    }
    $|  }
    $|  accept_out[0]=n;
    $|  accept_out[1]=next_tok;
    $|}
    $|// Device-side position advance for GPU-resident speculative rounds.
    $|OP positions_dev(int* base_pos,const int* accept_out){
    $|  if(!threadIdx.x)base_pos[0]+=accept_out[0];
    $|}
    $|// Side-stream paced L2 weight prefetcher for GB10's 24 MB L2 cache.
    $|// Touches one 128-byte cache line per warp with bounded pacing delay to avoid starving compute.
    $|OP l2_prefetch_paced(const uint4* __restrict__ src,int total_lines,int pace_cycles){
    $|  int stride=gridDim.x*blockDim.x;
    $|  int idx=blockIdx.x*blockDim.x+threadIdx.x;
    $|  unsigned sink=0u;
    $|  for(int line=idx;line<total_lines;line+=stride){
    $|    uint4 v=__ldg(src+(long long)line*8);
    $|    sink^=v.x;
    $|    if(pace_cycles>0){
    $|      unsigned long long t0=clock64();
    $|      while((int)(clock64()-t0)<pace_cycles){}
    $|    }
    $|  }
    $|  if(sink==0xdeadbeefu)asm volatile("");
    $|}
    $|
  sb.write_string(head)
  for r in 0..<5 {
    sb.write_string(
      "OP markov_bias_fp8_\{r}(const int* ids,const B* w1,const unsigned char* w2,const float* sc,B* y,const int* shortlist){markov_bias_fp8_impl<\{r}>(ids,w1,w2,sc,y,shortlist);}\n",
    )
  }
  sb.to_string()
}
