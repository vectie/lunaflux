///|
fn experts() -> String {
  let code =
    $|// Text router uses the text correction bias only for selection.
    $|OP select6(const float* logits,const __half* bias,int* ids,float* weight,const float* vl,const int* t){
    $|  logits+=blockIdx.y*384;ids+=blockIdx.y*6;weight+=blockIdx.y*6;
    $|  // Warp-local candidates, lower index wins ties as in the serial scan.
    $|  int i=threadIdx.x;
    $|  if(i>=32)return;
    $|  __shared__ float value[384],key[384];
    $|  for(int j=i;j<384;j+=32){
    $|    float x=float(logits[j]);
    $|    value[j]=sqrtf(fmaxf(x,0.f)+log1pf(expf(-fabsf(x))));
    $|    key[j]=value[j]+(visual_row(t)?vl[j]:float(bias[j]));
    $|  }
    $|  float total=1.e-20f;
    $|  for(int slot=0;slot<6;slot++){
    $|    __syncwarp();
    $|    int id=i;float best=key[i];
    $|    #pragma unroll
    $|    for(int j=i+32;j<384;j+=32){
    $|      if(key[j]>best){best=key[j];id=j;}
    $|    }
    $|    for(int d=16;d;d>>=1){
    $|      int other=__shfl_xor_sync(0xffffffff,id,d);
    $|      float v=__shfl_xor_sync(0xffffffff,best,d);
    $|      if(v>best||(best==v&&other<id)){best=v;id=other;}
    $|    }
    $|    if(!i){ids[slot]=id;total+=value[id];key[id]=-INFINITY;}
    $|  }
    $|  // The target always evaluates the complete top six. Biased order
    $|  // selects the experts, it is not a descending mass order for pruning.
    $|  if(!i)for(int j=0;j<6;j++)weight[j]=1.5f*(value[ids[j]]/total);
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
