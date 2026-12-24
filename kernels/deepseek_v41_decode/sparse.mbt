///|
/// Physical row stride shared by index selection and the host allocations.
pub const POSITION_CAPACITY : Int32 = 655360

///|
fn sparse() -> String {
  let code =
    $|// One query per row. Index keys share the lifetime of their parent pool.
    $|constexpr int shortlist=2048, top=512;
    $|OP index_key(const int* t,const B* k,const B* w,B* cache){
    $|  int r=blockIdx.y,i=threadIdx.x,pos=t[4*r+1],ratio=t[4*r+2];
    $|  if((pos+1)%ratio)return;
    $|  int row=pos/ratio;
    $|  B* dst=cache+row*128;
    $|  float x=i<128?float(k[128*r+i]):0.f;
    $|  float inv=rsqrtf(sum256(x*x)/128+1.e-20f);
    $|  if(i<128)dst[i]=B(x*inv*float(w[i]));
    $|  __syncthreads();
    $|  if(i<32)rotate_pair(dst,i,row*ratio,true,64);
    $|}
    $|OP index_rotate(const int* t,B* q){
    $|  int r=blockIdx.y;
    $|  if(threadIdx.x<32)rotate_pair(q+r*4096+blockIdx.x*128,threadIdx.x,t[r*4+1],true,64);
    $|}
    $|__device__ int visible(const int* t,int row){return (t[row*4+1]+1)/t[row*4+2];}
    $|// Eight adjacent keys per block. A later index can only see the 2048
    $|// blocks proposed by layer 20 after the two-stage threshold.
    $|OP index_score(const int* t,const B* q,const B* iw,const B* keys,const int* list,float* score){
    $|  int r=blockIdx.y,n=visible(t,r),tid=threadIdx.x,lane=tid%32;
    $|  if(n<=top)return;
    $|  bool refine=gridDim.z==2 && n>8*shortlist;
    $|  if(blockIdx.z || blockIdx.x>=(refine?shortlist:(n+7)/8))return;
    $|  __shared__ float query[4096];
    $|  FOR(i,4096)query[i]=float(q[r*4096+i]);
    $|  __syncthreads();
    $|  for(int b=blockIdx.x;b<(refine?shortlist:(n+7)/8);b+=gridDim.x){
    $|    int j=(refine?list[r*shortlist+b]:b)*8+tid/32;
    $|    float a=0;
    $|    if(j<n){
    $|      float k[4];
    $|      #pragma unroll
    $|      for(int i=0;i<4;i++)k[i]=float(keys[j*128+lane+i*32]);
    $|      for(int h=0;h<32;h++){
    $|        float d=0;
    $|        #pragma unroll
    $|        for(int i=0;i<4;i++)d+=query[h*128+lane+i*32]*k[i];
    $|        for(int s=16;s;s/=2)d+=__shfl_xor_sync(0xffffffff,d,s);
    $|        a+=fmaxf(d,0.f)*float(iw[32*r+h]);
    $|      }
    $|    }
    $|    if(!lane)score[r*capacity+b*8+tid/32]=j<n?a:-INFINITY;
    $|  }
    $|}
    $|OP block_max(const int* t,const float* score,float* maxima){
    $|  int r=blockIdx.y,n=visible(t,r);
    $|  if(n<=8*shortlist)return;
    $|  for(int b=blockIdx.x*256+threadIdx.x;b<(n+7)/8;b+=gridDim.x*256){
    $|    float v=-INFINITY;
    $|    for(int j=0;j<8;j++)v=fmaxf(v,score[r*capacity+8*b+j]);
    $|    maxima[r*(capacity/8)+b]=v;
    $|  }
    $|}
    $|__device__ unsigned ordered(float x){
    $|  unsigned u=__float_as_uint(x);
    $|  return u^((u>>31)?0xffffffffu:0x80000000u);
    $|}
    $|// Find the kth value with four radix passes, then compact in input order.
    $|// Equal scores break by key position, also when an entire page ties.
    $|template<int K> __device__ void select_keys(const float* s,int n,int* out,const int* blocks){
    $|  __shared__ int count[256],prefix[8],left;
    $|  __shared__ unsigned cutoff;
    $|  int tid=threadIdx.x,lane=tid%32,warp=tid/32;
    $|  if(!tid){cutoff=0;left=K;}
    $|  __syncthreads();
    $|  unsigned mask=0;
    $|  for(int shift=24;shift>=0;shift-=8){
    $|    count[tid]=0;__syncthreads();
    $|    FOR(i,n){
    $|      unsigned v=ordered(s[i]);
    $|      if((v&mask)==cutoff)atomicAdd(count+((v>>shift)&255),1);
    $|    }
    $|    __syncthreads();
    $|    // One warp scans 32 groups of eight digits in descending order.
    $|    // Only the lane containing the kth element refines the cutoff.
    $|    if(!warp){
    $|      int rank=left,first=255-8*lane,sum=0;
    $|      #pragma unroll
    $|      for(int j=0;j<8;j++)sum+=count[first-j];
    $|      int inclusive=sum;
    $|      for(int step=1;step<32;step*=2){
    $|        int prior=__shfl_up_sync(0xffffffff,inclusive,step);
    $|        if(lane>=step)inclusive+=prior;
    $|      }
    $|      rank-=inclusive-sum;
    $|      if(rank>0 && rank<=sum){
    $|        for(int j=0;j<8;j++){
    $|          int digit=first-j;
    $|          if(rank>count[digit])rank-=count[digit];
    $|          else{cutoff|=unsigned(digit)<<shift;left=rank;break;}
    $|        }
    $|      }
    $|    }
    $|    mask|=255u<<shift;__syncthreads();
    $|  }
    $|  // Carry counts in registers. Pack greater and equal separately
    $|  // so the first remaining ties are retained in exact input order.
    $|  int used=0,remain=left;
    $|  for(int base=0;base<n;base+=256){
    $|    int j=base+tid;
    $|    unsigned v=j<n?ordered(s[j]):0;
    $|    unsigned ties=__ballot_sync(0xffffffff,j<n&&v==cutoff);
    $|    unsigned greater=__ballot_sync(0xffffffff,j<n&&v>cutoff);
    $|    if(!lane)prefix[warp]=(__popc(ties)<<16)+__popc(greater);
    $|    __syncthreads();
    $|    int before=0,total=0;
    $|    #pragma unroll
    $|    for(int w=0;w<8;w++){
    $|      int pair=prefix[w];
    $|      if(w<warp)before+=pair;
    $|      total+=pair;
    $|    }
    $|    __syncthreads();
    $|    if(j<n){
    $|      unsigned prior=(1u<<lane)-1;
    $|      int tie_index=(before>>16)+__popc(ties&prior);
    $|      if(v>cutoff || (v==cutoff && tie_index<remain)){
    $|        int dest=used+(before&65535)+__popc(greater&prior)+min(remain,tie_index);
    $|        out[dest]=blocks?blocks[j/8]*8+(j%8):j;
    $|      }
    $|    }
    $|    int take=min(remain,total>>16);
    $|    used+=(total&65535)+take;
    $|    remain-=take;
    $|    if(used==K)break;
    $|  }
    $|}
    $|OP pick_blocks(const int* t,const float* s,int* list){
    $|  int r=blockIdx.y,n=visible(t,r);
    $|  if(n>8*shortlist)select_keys<shortlist>(s+r*(capacity/8),(n+7)/8,list+r*shortlist,nullptr);
    $|}
    $|OP pick_keys(const int* t,const float* s,const int* list,int* sel){
    $|  int r=blockIdx.y,n=visible(t,r);
    $|  bool refine=gridDim.z==2&&n>8*shortlist;
    $|  if(n>top&&!blockIdx.z)select_keys<top>(s+r*capacity,refine?8*shortlist:n,sel+r*top,refine?list+r*shortlist:nullptr);
    $|}
    $|OP argmax(const B* logits,int* token){
    $|  logits+=blockIdx.y*129280;token+=blockIdx.y;
    $|  __shared__ float score[256];__shared__ int id[256];
    $|  int i=threadIdx.x,j=-1;float best=-INFINITY;
    $|  FOR(k,129280){
    $|    float v=float(logits[k]);
    $|    if(!isfinite(v)){j=-1;best=INFINITY;break;}
    $|    if(v>best){j=k;best=v;}
    $|  }
    $|  score[i]=best;id[i]=j;__syncthreads();
    $|  for(int d=128;d;d>>=1){
    $|    if(i<d&&(score[i+d]>score[i]||(score[i+d]==score[i]&&id[i+d]<id[i]))){
    $|      score[i]=score[i+d];id[i]=id[i+d];
    $|    }
    $|    __syncthreads();
    $|  }
    $|  if(!i)token[0]=id[0];
    $|}
    $|OP argmax_tp(const B* logits,float* best_val,int* best_id,const Pair* p){
    $|  logits+=blockIdx.y*64640;
    $|  int base=int(p->rank)*64640;
    $|  __shared__ float score[256];__shared__ int id[256];
    $|  int i=threadIdx.x,j=-1;float best=-INFINITY;
    $|  FOR(k,64640){
    $|    float v=float(__ldg(logits+k));
    $|    if(!isfinite(v)){j=-1;best=INFINITY;break;}
    $|    if(v>best){j=base+k;best=v;}
    $|  }
    $|  score[i]=best;id[i]=j;__syncthreads();
    $|  for(int d=128;d;d>>=1){
    $|    if(i<d&&(score[i+d]>score[i]||(score[i+d]==score[i]&&id[i+d]<id[i]))){
    $|      score[i]=score[i+d];id[i]=id[i+d];
    $|    }
    $|    __syncthreads();
    $|  }
    $|  if(!i){best_val[blockIdx.y]=score[0];best_id[blockIdx.y]=id[0];}
    $|}
  code
}
