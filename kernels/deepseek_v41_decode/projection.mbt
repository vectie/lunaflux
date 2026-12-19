///|
fn projection() -> String {
  let code =
    $|// Per-shard byte offsets. Routed projections use exactly the six selected
    $|// experts and shared slot 384, without pulling ids out of the graph.
    $|struct Matrix {long long tr,su,sv,bits;};
    $|__device__ Matrix matrix(const Matrix* table,const int* ids,int r){
    $|  int s=blockIdx.z;
    $|  if(gridDim.z==7 || gridDim.z==14){
    $|    int j=gridDim.z==14?s/2:s;
    $|    int e=j==6?384:ids[r*6+j];
    $|    return table[3*e+(gridDim.z==14?s%2:2)];
    $|  }
    $|  return table[s];
    $|}
    $|__device__ __forceinline__ float wht(float v,float* s){
    $|  int i=threadIdx.x;
    $|  #pragma unroll
    $|  for(int d=1;d<32;d*=2){
    $|    float peer=__shfl_xor_sync(0xffffffffu,v,d);
    $|    v=(i&d)?peer-v:v+peer;
    $|  }
    $|  #pragma unroll
    $|  for(int d=32;d<128;d*=2){
    $|    __syncthreads();s[i]=v;__syncthreads();
    $|    float peer=s[i^d];v=(i&d)?peer-v:v+peer;
    $|  }
    $|  __syncthreads();return v;
    $|}
    $|OP transform(const char* base,const Matrix* m,const int* ids,const B* x,float* hx){
    $|  __shared__ float tmp[128];
    $|  int i=blockIdx.x*128+threadIdx.x,k=gridDim.x*128;
    $|  int slot=blockIdx.y*gridDim.z+blockIdx.z;
    $|  Matrix d=matrix(m,ids,blockIdx.y);
    $|  float v=float(x[(gridDim.z==14?blockIdx.y:slot)*k+i])*float(((const __half*)(base+d.su))[i]);
    $|  hx[slot*k+i]=wht(v,tmp);
    $|}
    $|// Each lane owns two columns sharing a consecutive 32-code packet.
    $|// Load a single wrap word and the packet once. Preserve serial FP32 FMA
    $|// order per column, including when broadcasting weights over a prompt.
    $|template<int HB,int R>
    $|__device__ __forceinline__ void dot_pair(const unsigned* __restrict__ tr,const float* __restrict__ hx,
    $|    const __half* sv,B* y,int k,int n,int stride){
    $|  constexpr int words=HB*4;
    $|  const int lane=threadIdx.x&7, tile=blockIdx.x*16+threadIdx.x/8;
    $|  float sums[R][2]={};
    $|  #pragma unroll 4
    $|  for(int i=0;i<k;i+=16){
    $|    const unsigned* t=tr+((long long)(i/16)*(n/16)+tile)*words;
    $|    int start=lane*HB*16, idx=start>>5;
    $|    unsigned pack[1+(HB+1)/2];
    $|    pack[0]=t[idx?idx-1:words-1];
    $|    #pragma unroll
    $|    for(int b=0;b<(HB+1)/2;b++)pack[b+1]=t[idx+b];
    $|    #pragma unroll
    $|    for(int u=0;u<16;u++){
    $|      #pragma unroll
    $|      for(int j=0;j<2;j++){
    $|        int p=((u&6)<<2)+4*j+((u&8)>>2)+(u&1);
    $|        int bit=(start&31)+16+(((p+1)*HB)>>1);
    $|        int a=bit>>5;
    $|        unsigned state=__funnelshift_l(pack[min(a+1,(HB+1)/2)],pack[a],bit&31)>>16;
    $|        unsigned z=state*0x83DCD12Du,h;
    $|        asm("dp4a.u32.u32 %0, %1, 0x01010101, 1024;" : "=r"(h) : "r"(z));
    $|        float w=fmaf((float)h,0.00676727294921875f,-10.3828125f);
    $|        #pragma unroll
    $|        for(int r=0;r<R;r++) sums[r][j]=fmaf(hx[r*stride*k+i+u],w,sums[r][j]);
    $|      }
    $|    }
    $|  }
    $|  __shared__ float col[256],tmp[128];
    $|  #pragma unroll
    $|  for(int r=0;r<R;r++){
    $|    int local=threadIdx.x/8*16+lane;
    $|    col[local]=sums[r][0];col[local+8]=sums[r][1];__syncthreads();
    $|    #pragma unroll
    $|    for(int j=0;j<2;j++){
    $|      int o=threadIdx.x+j*128,c=blockIdx.x*256+o;
    $|      float v=wht(col[o],tmp);
    $|      y[r*stride*n+c]=B((v*(1.f/128.f))*float(sv[c]));
    $|    }
    $|  }
    $|}
    $|template<int R> __device__ void project(const char* base,const Matrix* m,const int* ids,const float* hx,B* y){
    $|  int row=blockIdx.y*R,slot=row*gridDim.z+blockIdx.z;
    $|  Matrix d=matrix(m,ids,row);
    $|  int n=gridDim.x*256;
    $|  int k=gridDim.z==14?H:gridDim.z==7?2304:gridDim.z==8?4096:
    $|        n==4096||n==32768?1280:n==H?8192:H;
    $|  const auto tr=(const unsigned*)(base+d.tr);
    $|  const auto sv=(const __half*)(base+d.sv);
    $|  hx+=slot*k;y+=slot*n;
    $|  if(d.bits==5)dot_pair<5,R>(tr,hx,sv,y,k,n,gridDim.z);
    $|  else if(d.bits==6)dot_pair<6,R>(tr,hx,sv,y,k,n,gridDim.z);
    $|  else if(d.bits==10)dot_pair<10,R>(tr,hx,sv,y,k,n,gridDim.z);
    $|  else dot_pair<12,R>(tr,hx,sv,y,k,n,gridDim.z);
    $|}
    $|OP mat_single(const char* b,const Matrix* m,const int* ids,const float* x,B* y){project<1>(b,m,ids,x,y);}
    $|OP mat_four(const char* b,const Matrix* m,const int* ids,const float* x,B* y){project<4>(b,m,ids,x,y);}
  code
}
