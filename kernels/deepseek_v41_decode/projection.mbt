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
    $|    if(e<0)return Matrix{-1,0,0,0};
    $|    return table[3*e+(gridDim.z==14?s%2:2)];
    $|  }
    $|  return table[s];
    $|}
    $|__device__ __forceinline__ float wht(float v,float* s){
    $|  int i=threadIdx.x, lane=i&31, w=i>>5;
    $|  #pragma unroll
    $|  for(int d=1;d<32;d*=2){
    $|    float peer=__shfl_xor_sync(0xffffffffu,v,d);
    $|    v=(i&d)?peer-v:v+peer;
    $|  }
    $|  s[i]=v;
    $|  __syncthreads();
    $|  float q0=s[lane], q1=s[32+lane], q2=s[64+lane], q3=s[96+lane];
    $|  __syncthreads();
    $|  float a=q0+q1, b=q0-q1, c=q2+q3, d=q2-q3;
    $|  return (w==0)?(a+c):(w==1)?(b+d):(w==2)?(a-c):(b-d);
    $|}
    $|OP transform(const char* base,const Matrix* m,const int* ids,const B* x,float* hx,const int* token){
    $|  __shared__ float tmp[128];
    $|  int i=blockIdx.x*128+threadIdx.x,k=gridDim.x*128;
    $|  // The peer owns the remaining heads. Its activations are absent
    $|  // until the row-parallel output projection finishes reducing.
    $|  if(gridDim.z==8||k==8192){
    $|    int side=(token[0]>>20)-1;
    $|    if(side>=0 && (k==8192?i/4096:int(blockIdx.z)/4)!=side)return;
    $|  }
    $|  int slot=blockIdx.y*gridDim.z+blockIdx.z;
    $|  Matrix d=matrix(m,ids,blockIdx.y);
    $|  if(d.tr<0)return;
    $|  int su_off=(gridDim.z==7 && (token[0]>>20)>0)?((token[0]>>20)-1)*1152:0;
    $|  float v=float(__ldg(x+(gridDim.z==14?blockIdx.y:slot)*k+i))*float(__ldg(((const __half*)(base+d.su))+su_off+i));
    $|  hx[slot*k+i]=wht(v,tmp);
    $|}
    $|// FP16-output WHT transform for TP2 Tensor Core MMA (bit-exact with in-loop float->half).
    $|OP transform_h(const char* base,const Matrix* m,const int* ids,const B* x,__half* hx,const int* token){
    $|  __shared__ float tmp[128];
    $|  int i=blockIdx.x*128+threadIdx.x,k=gridDim.x*128;
    $|  if(gridDim.z==8||k==8192){
    $|    int side=(token[0]>>20)-1;
    $|    if(side>=0 && (k==8192?i/4096:int(blockIdx.z)/4)!=side)return;
    $|  }
    $|  int slot=blockIdx.y*gridDim.z+blockIdx.z;
    $|  Matrix d=matrix(m,ids,blockIdx.y);
    $|  if(d.tr<0)return;
    $|  int su_off=(gridDim.z==7 && (token[0]>>20)>0)?((token[0]>>20)-1)*1152:0;
    $|  float v=float(__ldg(x+(gridDim.z==14?blockIdx.y:slot)*k+i))*float(__ldg(((const __half*)(base+d.su))+su_off+i));
    $|  hx[(long long)slot*k+i]=__float2half_rn(wht(v,tmp));
    $|}
    $|// Each lane owns two columns sharing a consecutive 32-code packet.
    $|// Load a single wrap word and the packet once. Preserve serial FP32 FMA
    $|// order per column, including when broadcasting weights over a prompt.
    $|template<int HB,int R,bool Partial=false>
    $|__device__ __forceinline__ void dot_pair(const unsigned* __restrict__ tr,const float* __restrict__ hx,
    $|    const __half* sv,B* y,int k,int n,int stride,int offset=0,int full=0,int width=H){
    $|  constexpr int words=HB*4;
    $|  const int lane=threadIdx.x&7, sw=threadIdx.x>>3, tile=blockIdx.x*16+sw+offset/16;
    $|  __shared__ unsigned sm_tile[16][words];
    $|  float sums[R][2]={};
    $|  #pragma unroll 2
    $|  for(int i=0;i<(tile<n/16?k:0);i+=16){
    $|    const unsigned* t=tr+((long long)(i/16)*(n/16)+tile)*words;
    $|    const uint4* tv=reinterpret_cast<const uint4*>(t);
    $|    uint4* sm=reinterpret_cast<uint4*>(sm_tile[sw]);
    $|    if(lane<HB)sm[lane]=__ldg(tv+lane);
    $|    if constexpr(HB>8){if(lane+8<HB)sm[lane+8]=__ldg(tv+lane+8);}
    $|    __syncwarp();
    $|    const unsigned* ts=sm_tile[sw];
    $|    int start=lane*HB*16, idx=start>>5;
    $|    unsigned pack[2+(HB+1)/2];
    $|    pack[0]=ts[idx?idx-1:words-1];
    $|    #pragma unroll
    $|    for(int b=0;b<(HB+1)/2;b++)pack[b+1]=ts[idx+b];
    $|    pack[1+(HB+1)/2]=0u;
    $|    #pragma unroll
    $|    for(int u=0;u<16;u++){
    $|      #pragma unroll
    $|      for(int j=0;j<2;j++){
    $|        int p=((u&6)<<2)+4*j+((u&8)>>2)+(u&1);
    $|        int bit=(start&31)+16+(((p+1)*HB)>>1);
    $|        int a=bit>>5;
    $|        unsigned state=__funnelshift_l(pack[a+1],pack[a],bit&31)>>16;
    $|        unsigned z=state*0x83DCD12Du,h;
    $|        asm("dp4a.u32.u32 %0, %1, 0x01010101, 1024;" : "=r"(h) : "r"(z));
    $|        float w=fmaf((float)h,0.00676727294921875f,-10.3828125f);
    $|        #pragma unroll
    $|        for(int r=0;r<R;r++) sums[r][j]=fmaf(__ldg(hx+r*stride*k+i+u),w,sums[r][j]);
    $|      }
    $|    }
    $|  }
    $|  __shared__ float col[256],tmp[128];
    $|  #pragma unroll
    $|  for(int r=0;r<R;r++){
    $|    int local=threadIdx.x/8*16+lane;
    $|    col[local]=sums[r][0];col[local+8]=sums[r][1];__syncthreads();
    $|    if constexpr(Partial){
    $|      int base=(r*gridDim.z)*width*0; // unused
    $|      (void)base;
    $|      int dst_off=r*(full?full:width)+blockIdx.x*256+threadIdx.x;
    $|      reinterpret_cast<float*>(y)[dst_off]=col[threadIdx.x];
    $|      if(blockIdx.x*256+threadIdx.x+128<width)reinterpret_cast<float*>(y)[dst_off+128]=col[threadIdx.x+128];
    $|      __syncthreads();
    $|    }else{
    $|    #pragma unroll
    $|    for(int j=0;j<2;j++){
    $|      int o=threadIdx.x+j*128,c=blockIdx.x*256+o;
    $|      if(c+offset>=n)break;
    $|      float v=wht(col[o],tmp);
    $|      y[r*stride*(full?full:n)+c]=B((v*(1.f/128.f))*float(sv[c]));
    $|    }
    $|    }
    $|  }
    $|}
    $|template<int R,bool TP=false> __device__ void project(const char* base,const Matrix* m,const int* ids,const float* hx,B* y,int rank=0){
    $|  int row=blockIdx.y*R,slot=row*gridDim.z+blockIdx.z;
    $|  Matrix d=matrix(m,ids,row);
    $|  if(d.tr<0)return;
    $|  bool packed=TP&&(gridDim.z==14);
    $|  int n=packed?1152:gridDim.x*256*(TP&&gridDim.z==1?2:1);
    $|  if(TP&&gridDim.z==8&&blockIdx.z/4!=rank)return;
    $|  int k=gridDim.z==14?H:gridDim.z==7?(TP?1152:2304):gridDim.z==8?4096:
    $|        n==4096||n==32768?1280:n==H?8192:H;
    $|  const auto tr=(const unsigned*)(base+d.tr);
    $|  auto sv=(const __half*)(base+d.sv);
    $|  int full=packed?n*2:n;
    $|  int shift=TP&&gridDim.z!=8&&gridDim.z!=7?rank*(full/2):0;
    $|  hx+=slot*k;y+=slot*full+shift;sv+=shift;
    $|  if(d.bits==5)dot_pair<5,R>(tr,hx,sv,y,k,n,gridDim.z,packed?0:shift,full);
    $|  else if(d.bits==6)dot_pair<6,R>(tr,hx,sv,y,k,n,gridDim.z,packed?0:shift,full);
    $|  else if(d.bits==8)dot_pair<8,R>(tr,hx,sv,y,k,n,gridDim.z,packed?0:shift,full);
    $|  else if(d.bits==10)dot_pair<10,R>(tr,hx,sv,y,k,n,gridDim.z,packed?0:shift,full);
    $|  else dot_pair<12,R>(tr,hx,sv,y,k,n,gridDim.z,packed?0:shift,full);
    $|}
    $|OP mat_single(const char* b,const Matrix* m,const int* ids,const float* x,B* y){project<1>(b,m,ids,x,y);}
    $|OP mat_single_2(const char* b,const Matrix* m,const int* ids,const float* x,B* y){project<2>(b,m,ids,x,y);}
    $|OP mat_single_3(const char* b,const Matrix* m,const int* ids,const float* x,B* y){project<3>(b,m,ids,x,y);}
    $|OP mat_single_4(const char* b,const Matrix* m,const int* ids,const float* x,B* y){project<4>(b,m,ids,x,y);}
    $|OP mat_single_5(const char* b,const Matrix* m,const int* ids,const float* x,B* y){project<5>(b,m,ids,x,y);}
    $|OP mat_single_6(const char* b,const Matrix* m,const int* ids,const float* x,B* y){project<6>(b,m,ids,x,y);}
    $|OP mat_four(const char* b,const Matrix* m,const int* ids,const float* x,B* y){project<4>(b,m,ids,x,y);}
    $|OP mat_tp(const char* b,const Matrix* m,const int* ids,const float* x,B* y,const Pair* p){project<1,true>(b,m,ids,x,y,p->rank);}
    $|OP mat_tp_four(const char* b,const Matrix* m,const int* ids,const float* x,B* y,const Pair* p){project<4,true>(b,m,ids,x,y,p->rank);}
    $|OP mat_wo(const char* b,const Matrix* m,const float* hx,B* out,const Pair* p){
    $|  int shift=p->rank*4096;
    $|  const auto w=(const unsigned*)(b+m->tr)+(long long)shift*H*m->bits/64;
    $|  const float* x=hx+blockIdx.y*8192+shift;
    $|  out+=blockIdx.y*H*2;
    $|  if(m->bits==5)dot_pair<5,1,true>(w,x,nullptr,out,4096,H,1);
    $|  else if(m->bits==6)dot_pair<6,1,true>(w,x,nullptr,out,4096,H,1);
    $|  else if(m->bits==8)dot_pair<8,1,true>(w,x,nullptr,out,4096,H,1);
    $|  else if(m->bits==10)dot_pair<10,1,true>(w,x,nullptr,out,4096,H,1);
    $|  else dot_pair<12,1,true>(w,x,nullptr,out,4096,H,1);
    $|}
    $|OP mat_finish(const char* b,const Matrix* m,const float* sum,B* out){
    $|  __shared__ float tmp[128];
    $|  int i=blockIdx.x*128+threadIdx.x,j=blockIdx.y*H+i;
    $|  float v=wht(sum[j],tmp);
    $|  out[j]=B((v*(1.f/128.f))*float(reinterpret_cast<const __half*>(b+m->sv)[i]));
    $|}
    $|// Bit-exact fusion of mat_finish + scatter (eliminates out DRAM round-trip & 40 launches/step).
    $|__device__ __forceinline__ void finish_column(const char* b,const Matrix* m,float sum,B* x,const float* p,int i){
    $|  __shared__ float tmp[128];
    $|  float v=wht(sum,tmp);
    $|  float yi=float(B((v*(1.f/128.f))*float(reinterpret_cast<const __half*>(b+m->sv)[i])));
    $|  scatter_column(x,p,i,yi);
    $|}
    $|OP mat_finish_scatter(const char* b,const Matrix* m,const float* sum,B* x,const float* p){
    $|  int i=blockIdx.x*128+threadIdx.x;
    $|  finish_column(b,m,sum[blockIdx.y*H+i],x,p,i);
    $|}
    $|OP mat_reduce_scatter(const uint4* const* received,const char* b,const Matrix* m,const float* sum,B* x,const float* p){
    $|  int i=blockIdx.x*128+threadIdx.x,j=blockIdx.y*H+i;
    $|  finish_column(b,m,float(B(sum[j]))+peer_bf16(received,j),x,p,i);
    $|}
  code
}
