///|
fn prefill_pair() -> String {
  let code =
    $|// Adjacent TP heads use the identical KV list. Every warp loads
    $|// one key and reuses it for the head group.
    $|// Preserve the uint4 channel order, FP32 sums, and four-way value split.
    $|template<int Heads>
    $|__device__ __forceinline__ void attend_heads(const int* t,B* q,const B* window,const B* pooled,const float* sink,const int* sel,B* out){
    $|  t+=blockIdx.y*4;sel+=blockIdx.y*512;
    $|  const int h=Heads*blockIdx.x+32*((t[0]>>20)-1),pos=t[1],ratio=t[2];
    $|  const int tid=threadIdx.x,lane=tid&31;
    $|  const int nw=min(pos+1,128),nc=ratio?(pos+1)/ratio:0,n=nw+min(nc,512);
    $|  __shared__ int offsets[640];
    $|  __shared__ float weights[Heads][640],partial[Heads][8],den[Heads];
    $|  B* x=q+blockIdx.y*32768+h*512;
    $|  FOR(j,n)offsets[j]=512*(j<nw?(t[3]>1024?(128+int(blockIdx.y)+j+128*((pos-j)/128)-pos):((j+128*((pos-j)/128))&1023)):nc>512?sel[j-nw]:j-nw);
    $|  if(tid<32*Heads)rotate_pair(x+512*(tid>>5),lane,pos,ratio>0);
    $|  __syncthreads();
    $|  float query[Heads][16];
    $|  #pragma unroll
    $|  for(int a=0;a<Heads;a++){
    $|    #pragma unroll
    $|    for(int b=0;b<2;b++){
    $|      uint4 v=reinterpret_cast<const uint4*>(x+a*512)[lane+b*32];
    $|      const B* k=reinterpret_cast<const B*>(&v);
    $|      #pragma unroll
    $|      for(int i=0;i<8;i++)query[a][b*8+i]=float(k[i]);
    $|    }
    $|  }
    $|  for(int j=tid>>5;j<n;j+=8){
    $|    const uint4* key=reinterpret_cast<const uint4*>((j<nw?window:pooled)+offsets[j]);
    $|    float d[Heads]={};
    $|    #pragma unroll
    $|    for(int b=0;b<2;b++){
    $|      uint4 v=__ldg(key+lane+b*32);
    $|      const B* k=reinterpret_cast<const B*>(&v);
    $|      #pragma unroll
    $|      for(int i=0;i<8;i++){
    $|        #pragma unroll
    $|        for(int a=0;a<Heads;a++)d[a]=fmaf(query[a][b*8+i],float(k[i]),d[a]);
    $|      }
    $|    }
    $|    #pragma unroll
    $|    for(int a=0;a<Heads;a++){
    $|      for(int s=16;s;s>>=1)d[a]+=__shfl_xor_sync(0xffffffff,d[a],s);
    $|      if(!lane)weights[a][j]=d[a]*0.044194173824f;
    $|    }
    $|  }
    $|  __syncthreads();
    $|  #pragma unroll
    $|  for(int a=0;a<Heads;a++){
    $|    float peak=sink[h+a];FOR(j,n)peak=fmaxf(peak,weights[a][j]);
    $|    for(int s=16;s;s>>=1)peak=fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,s));
    $|    if(!lane)partial[a][tid>>5]=peak;
    $|  }
    $|  __syncthreads();
    $|  #pragma unroll
    $|  for(int a=0;a<Heads;a++){
    $|    float peak=partial[a][tid&7];
    $|    for(int s=4;s;s>>=1)peak=fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,s));
    $|    FOR(j,n)weights[a][j]=expf(weights[a][j]-peak);
    $|    if(tid==a)den[a]=expf(sink[h+a]-peak);
    $|  }
    $|  __syncthreads();
    $|  if(tid<Heads){
    $|    float sum=den[tid];
    $|    for(int j=0;j<n;j++)sum+=weights[tid][j];
    $|    den[tid]=sum;
    $|  }
    $|  __syncthreads();
    $|  FOR(j,n){for(int a=0;a<Heads;a++)weights[a][j]/=den[a];}
    $|  __syncthreads();
    $|  const int grp=tid>>6,col=tid&63;
    $|  float z[Heads][8]={};
    $|  #pragma unroll 2
    $|  for(int j=grp;j<n;j+=4){
    $|    uint4 v=__ldg(reinterpret_cast<const uint4*>((j<nw?window:pooled)+offsets[j])+col);
    $|    const B* k=reinterpret_cast<const B*>(&v);
    $|    #pragma unroll
    $|    for(int a=0;a<Heads;a++){
    $|      float w=weights[a][j];
    $|      #pragma unroll
    $|      for(int i=0;i<8;i++)z[a][i]=fmaf(w,float(k[i]),z[a][i]);
    $|    }
    $|  }
    $|  __shared__ float pv[Heads][3][8][64];
    $|  B* y=out+blockIdx.y*32768+h*512;
    $|  if(grp>0){
    $|    #pragma unroll
    $|    for(int a=0;a<Heads;a++){
    $|      #pragma unroll
    $|      for(int i=0;i<8;i++)pv[a][grp-1][i][col]=z[a][i];
    $|    }
    $|  }
    $|  __syncthreads();
    $|  if(grp==0){
    $|    #pragma unroll
    $|    for(int a=0;a<Heads;a++){
    $|      uint4 v;
    $|      B* b=reinterpret_cast<B*>(&v);
    $|      #pragma unroll
    $|      for(int i=0;i<8;i++)b[i]=B(z[a][i]+pv[a][0][i][col]+pv[a][1][i][col]+pv[a][2][i][col]);
    $|      reinterpret_cast<uint4*>(y+a*512)[col]=v;
    $|    }
    $|  }
    $|  __syncthreads();
    $|  if(tid<32*Heads)rotate_pair(y+512*(tid>>5),lane,-pos,ratio>0);
    $|}
    $|OP attend_prefill_pair(const int* t,B* q,const B* w,const B* p,const float* s,const int* sel,B* y){attend_heads<2>(t,q,w,p,s,sel,y);}
    $|OP attend_prefill_quad(const int* t,B* q,const B* w,const B* p,const float* s,const int* sel,B* y){attend_heads<4>(t,q,w,p,s,sel,y);}
    $|// Full prefill stripes score four keys per warp. Broadcast the same
    $|// query to each group without changing the per-head addition tree.
    $|OP index_score_four(const int* t,const B* q,const B* iw,const B* keys,const int* list,float* score){
    $|  const int r=blockIdx.y,n=visible(t,r),tid=threadIdx.x,lane=tid%32;
    $|  const bool refine=gridDim.z==2 && n>8*shortlist;
    $|  const int span=refine?8*shortlist:n;
    $|  if(blockIdx.z || n<=top || blockIdx.x*32>=span)return;
    $|  __shared__ float query[4096];
    $|  FOR(i,4096)query[i]=float(q[r*4096+i]);
    $|  __syncthreads();
    $|  for(int j=blockIdx.x*32+(tid/32)*4;j<((span+7)&~7);j+=gridDim.x*32){
    $|    // Four consecutive candidates always belong to one block of eight.
    $|    // Score in shortlist order. Only the gather uses original key IDs.
    $|    int base=refine?8*list[r*shortlist+j/8]+(j&7):j;
    $|    float k[4][4]={}, a[4]={};
    $|    #pragma unroll
    $|    for(int b=0;b<4;b++){
    $|      if(base+b<n){
    $|        #pragma unroll
    $|        for(int i=0;i<4;i++)k[b][i]=float(keys[(base+b)*128+lane+i*32]);
    $|      }
    $|    }
    $|    #pragma unroll 2
    $|    for(int h=0;h<32;h++){
    $|      float d[4]={};
    $|      #pragma unroll
    $|      for(int i=0;i<4;i++){
    $|        float u=query[h*128+lane+i*32];
    $|        #pragma unroll
    $|        for(int b=0;b<4;b++)d[b]+=u*k[b][i];
    $|      }
    $|      #pragma unroll
    $|      for(int s=16;s;s/=2){
    $|        #pragma unroll
    $|        for(int b=0;b<4;b++)d[b]+=__shfl_xor_sync(0xffffffff,d[b],s);
    $|      }
    $|      #pragma unroll
    $|      for(int b=0;b<4;b++)a[b]+=fmaxf(d[b],0.f)*float(iw[32*r+h]);
    $|    }
    $|    if(!lane){
    $|      #pragma unroll
    $|      for(int b=0;b<4;b++)score[r*capacity+j+b]=base+b<n?a[b]:-INFINITY;
    $|    }
    $|  }
    $|}
  code
}
