///|
fn experts() -> String {
  let code =
    $|// Text router uses the text correction bias only for selection.
    $|// All six routes survive, with lower expert IDs winning ties.
    $|__device__ __forceinline__ void select_row6(const float* logits,const __half* bias,int* ids,
    $|    float* weight,const float* vl,const int* t,int row,float* value,float* key,int* pick){
    $|  int lane=threadIdx.x&31;
    $|  bool image=(t[4*row]&0xfffff)==129280;
    $|  #pragma unroll
    $|  for(int j=lane;j<384;j+=32){
    $|    float x=logits[row*384+j];
    $|    float v=sqrtf(fmaxf(x,0.f)+log1pf(expf(-fabsf(x))));
    $|    value[j]=v;
    $|    key[j]=v+(image?vl[j]:float(bias[j]));
    $|  }
    $|  float total=1.e-20f;
    $|  for(int slot=0;slot<6;slot++){
    $|    __syncwarp();
    $|    int id=lane;float best=key[lane];
    $|    #pragma unroll
    $|    for(int j=lane+32;j<384;j+=32){
    $|      if(key[j]>best){best=key[j];id=j;}
    $|    }
    $|    for(int d=16;d;d>>=1){
    $|      int other=__shfl_xor_sync(0xffffffff,id,d);
    $|      float v=__shfl_xor_sync(0xffffffff,best,d);
    $|      if(v>best||(best==v&&other<id)){best=v;id=other;}
    $|    }
    $|    if(!lane){
    $|      ids[row*6+slot]=id;
    $|      if(pick)pick[row*6+slot]=id;
    $|      total+=value[id];
    $|      key[id]=-INFINITY;
    $|    }
    $|  }
    $|  if(!lane)for(int j=0;j<6;j++)weight[row*6+j]=1.5f*(value[ids[row*6+j]]/total);
    $|}
    $|OP select6(const float* logits,const __half* bias,int* ids,float* weight,const float* vl,const int* t){
    $|  __shared__ float value[384],key[384];
    $|  if(threadIdx.x<32)select_row6(logits,bias,ids,weight,vl,t,blockIdx.y,value,key,nullptr);
    $|}
    $|// Decode-only routing. One warp owns a row. At most 36 picks share
    $|// the CTA, so use one six-bit mask per expert instead of 128-row tables.
    $|OP select6_jobs(const float* logits,const __half* bias,int* ids,float* weight,
    $|                const float* vl,const int* t,int* eid,int* count,int* members){
    $|  int tid=threadIdx.x,row=tid/32,lane=tid%32,rows=t[3];
    $|  __shared__ int pick[36],base[384],leaders;
    $|  __shared__ unsigned seen[384];
    $|  __shared__ float value[6][384],key[6][384];
    $|  for(int j=tid;j<384;j+=256)seen[j]=0;
    $|  if(row<rows){
    $|    select_row6(logits,bias,ids,weight,vl,t,row,value[row],key[row],pick);
    $|  }
    $|  __syncthreads();
    $|  int n=6*rows,e=tid<n?pick[tid]:-1;
    $|  if(e>=0){
    $|    eid[tid]=-1;
    $|    atomicOr(seen+e,1u<<(tid/6));
    $|  }
    $|  __syncthreads();
    $|  unsigned bits=e>=0?seen[e]:0;
    $|  int prior=e<0?0:__popc(bits&((1u<<(tid/6))-1));
    $|  bool lead=e>=0 && !prior;
    $|  unsigned votes=__ballot_sync(0xffffffff,lead);
    $|  if(tid==0)leaders=__popc(votes);
    $|  __syncthreads();
    $|  if(lead){
    $|    int job=(row?leaders:0)+__popc(votes&((1u<<lane)-1));
    $|    eid[job]=e;count[job]=__popc(bits);base[e]=job;
    $|  }
    $|  __syncthreads();
    $|  if(e>=0)members[base[e]*8+prior]=tid;
    $|}
    $|OP swiglu(const B* gate,B* act,const int* t){
    $|  int slot=blockIdx.y*7+blockIdx.z;gate+=slot*4608;const B* up=gate+2304;
    $|  int i=blockIdx.x*256+threadIdx.x;
    $|  int side=(t[0]>>20)-1;
    $|  if(side>=0){
    $|    if(i/1152!=side)return;
    $|    float g=fminf(10.f,float(gate[i]));
    $|    act[slot*1152+(i-side*1152)]=B(g*sig(g)*fminf(10.f,fmaxf(-10.f,float(up[i]))));
    $|  }else{
    $|    float g=fminf(10.f,float(gate[i]));
    $|    act[slot*2304+i]=B(g*sig(g)*fminf(10.f,fmaxf(-10.f,float(up[i]))));
    $|  }
    $|}
    $|OP combine(const B* partial,const float* weights,B* y,const int* t){
    $|  partial+=blockIdx.y*7*H;weights+=blockIdx.y*6;y+=blockIdx.y*H;
    $|  int i=blockIdx.x*256+threadIdx.x;
    $|  if((t[0]>>20) && i/2560!=(t[0]>>20)-1)return;
    $|  float v=float(partial[6*H+i]);
    $|  for(int j=0;j<6;j++)v+=weights[j]*float(partial[j*H+i]);
    $|  y[i]=B(v);
    $|}
    $|__device__ __forceinline__ float expert_column(const B* partial,const float* weights,int i){
    $|  partial+=blockIdx.y*7*H;weights+=blockIdx.y*6;
    $|  float v=float(partial[6*H+i]);
    $|  for(int j=0;j<6;j++)if(weights[j]!=0.f)v+=weights[j]*float(partial[j*H+i]);
    $|  return v;
    $|}
    $|OP combine_tp(const B* partial,const float* weights,float* y){
    $|  int i=blockIdx.x*256+threadIdx.x;
    $|  y[blockIdx.y*H+i]=expert_column(partial,weights,i);
    $|}
    $|// Keep the same FP32 expert order and the same single BF16 rounding
    $|// on each rank. The local copy avoids reading back host-mapped TX.
    $|OP tp_expert_pack(const Pair* link,const B* partial,const float* weights,B* local){
    $|  int i=blockIdx.x*256+threadIdx.x,j=blockIdx.y*H+i;
    $|  B v=B(expert_column(partial,weights,i));
    $|  local[j]=v;
    $|  reinterpret_cast<B*>(link->tx)[j]=v;
    $|}
    $|OP tp_expert_scatter(const uint4* const* received,const B* local,B* x,const float* mix){
    $|  int i=blockIdx.x*256+threadIdx.x,j=blockIdx.y*H+i;
    $|  scatter_column(x,mix,i,float(local[j])+peer_bf16(received,j));
    $|}
  code
}
