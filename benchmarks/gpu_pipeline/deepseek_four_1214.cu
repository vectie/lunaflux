// Private follow-up to the ABC AOT module. Only the six-row main graph
// uses D,F,G. E changes the five-token proposal, never verification.
// D: independent routed and shared blocks in one grid, unchanged K sums.
template<int HB> __device__ __forceinline__ void quad_gate(
    const char* b,const Matrix* m,const int* ue,const int* count,
    const int* members,const __half* hx,float* dst,float* dense){
  if(blockIdx.y<36){
    abc_gu<HB>(b,m,ue,count,members,hx,dst);
  }else{
    int branch=blockIdx.z, part=blockIdx.y-36;
    constexpr int k=H/16,n=1152;
    auto tr=(const unsigned*)(b+m[3*384+branch].tr)+part*k*n*10/64;
    auto x=hx+(12+branch)*H+part*k;
    auto out=(B*)(dense+(branch*16+part)*n);
    dot_mma<10,6,true>(tr,x,nullptr,out,k,n,14*16,0,32*n,n);
  }
}
#define QUAD_G(HB) OP quad_gate_##HB(const char* b,const Matrix* m,const int* ue,const int* ct,const int* mem,const __half* x,float* dst,float* dense){quad_gate<HB>(b,m,ue,ct,mem,x,dst,dense);}
QUAD_G(5)
QUAD_G(6)

// E: one winner per 16 raw logits on tail rows. Preserve the first full
// correction and cross-rank choice. Normalize over the corrected subset.
// This is an approximate proposal. Its result must pass target verification.
OP quad_nominate(B* logits,int* ids){
  int row=blockIdx.y, j=blockIdx.x*256+threadIdx.x;
  if(j>=64640)return;
  B* base=logits+(row+1)*64640;
  float val=float(base[j]);int best=j;
  #pragma unroll
  for(int d=8;d;d>>=1){
    float z=__shfl_xor_sync(0xffffffff,val,d,16);
    int i=__shfl_xor_sync(0xffffffff,best,d,16);
    if(z>val||(z==val&&i<best)){val=z;best=i;}
  }
  if(!(j&15))ids[row*4040+j/16]=best;
  if(j!=best)base[j]=B(-INFINITY);
}
template<int R> __device__ __forceinline__ void quad_tail(
    const int* mtp,const B* w1,const __half* w2,B* logits,const int* ids){
  int tok=mtp[R],n=blockIdx.x*64+threadIdx.x;
  __shared__ float emb[256];
  for(int j=threadIdx.x;j<256;j+=64)
    emb[j]=(tok>=0&&tok<129280)?float(w1[tok*256+j]):0.f;
  __syncthreads();
  if(n>=4040)return;
  const int v=ids[(R-1)*4040+n];
  const auto ptr=(const uint4*)w2+(v/32)*1024+(v%32);
  float sum=0.f;
  #pragma unroll 8
  for(int i=0;i<32;i++){
    uint4 wb=__ldg(ptr+32*i);
    const __half* wp=(const __half*)&wb;
    #pragma unroll
    for(int j=0;j<8;j++)sum=fmaf(emb[i*8+j],float(wp[j]),sum);
  }
  auto y=logits+R*64640+v;
  *y=B(float(*y)+sum);
}
#define QUAD_T(R) OP quad_tail_##R(const int* mtp,const B* w1,const __half* w2,B* logits,const int* ids){quad_tail<R>(mtp,w1,w2,logits,ids);}
QUAD_T(1)
QUAD_T(2)
QUAD_T(3)
QUAD_T(4)

// F: placeholders consumed by diagnostic CUDA graph construction only.
OP quad_start(const int*){}
OP quad_join(const int*){}

// G: pack 6 x 5120 floats with four producer blocks. Publish once from
// the last arriving block. No waiting between blocks. Preserve FP32,
// the watchdog and acknowledgement protocol, and the separate add.
OP quad_send(const Pair* p,const float* src,const uint4** received,unsigned* arrived){
  int tid=threadIdx.x;
  for(int i=tid+blockIdx.x*256;i<6*H/4;i+=4*256)p->tx[i]=((const uint4*)src)[i];
  __threadfence_system();
  __syncthreads();
  __shared__ int last;
  if(!tid)last=atomicInc(arrived,3)==3;
  __syncthreads();
  if(last){
    const uint4* slot=exchange_pair(p,6*H/4);
    if(!tid)*received=slot;
  }
}
OP quad_zero(unsigned* count){if(!threadIdx.x)*count=0;}
// compare six rows x two branches x 16 partitions x 1152 columns
OP quad_compare(const unsigned* a,const unsigned* b,int* report){
  int i=blockIdx.x*256+threadIdx.x;
  unsigned v=a[i];
  if(v!=b[i])atomicAdd(report,1);
  if(v)atomicAdd(report+1,1);
  atomicAdd(report+2,1);
  if((v&0x7f800000u)==0x7f800000u)atomicAdd(report+3,1);
}
