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
    $|// Tensor Core 16-head-per-CTA MLA FlashAttention (grid_x=2, grid_y=rows, block_x=256).
    $|// All 16 heads share the exact same KV tile (4x fewer KV reads than quad + BF16 m16n8k16 MMA).
    $|// Works for local window, dense compressed, sparse shortlist, and 127-row decoder replay.
    $|template<bool Replay>
    $|__device__ __forceinline__ void attend_tc16_impl(
    $|    const int* t,B* q,const B* window,const B* pooled,const float* sink,const int* sel,B* out){
    $|  t+=blockIdx.y*4;sel+=blockIdx.y*512;
    $|  const int h0=16*blockIdx.x+32*((t[0]>>20)-1),pos=t[1],ratio=t[2];
    $|  const int tid=threadIdx.x,warp=tid>>5,lane=tid&31;
    $|  const int gid=lane>>2,tig=lane&3;
    $|  const int nw=Replay?int(blockIdx.y)+1:min(pos+1,128);
    $|  const int nc=ratio?(pos+1)/ratio:0, n=nw+min(nc,512);
    $|  __shared__ int offsets[640];
    $|  __shared__ __align__(16) B q_s[16][512];
    $|  __shared__ __align__(16) B kv_s[16][512];
    $|  __shared__ float s_red[4][16][16];
    $|  __shared__ __align__(16) B p_s[16][16];
    $|  __shared__ float row_m[16], row_l[16], row_alpha[16];
    $|  B* qrow=q+(long long)blockIdx.y*32768+h0*512;
    $|  FOR(j,n){
    $|    int off=j<nw?(Replay?((pos-int(blockIdx.y)+j)&1023):(t[3]>1024?(128+int(blockIdx.y)+j+128*((pos-j)/128)-pos):((j+128*((pos-j)/128))&1023))):(nc>512?sel[j-nw]:j-nw);
    $|    offsets[j]=512*off;
    $|  }
    $|  // Rotate 16 heads in parallel (8 warps x 2 heads each) and copy into q_s[16][512].
    $|  #pragma unroll
    $|  for(int hh=warp;hh<16;hh+=8)rotate_pair(qrow+hh*512,lane,pos,ratio>0);
    $|  __syncthreads();
    $|  for(int idx=tid;idx<16*64;idx+=256){
    $|    int hh=idx>>6, c8=idx&63;
    $|    reinterpret_cast<uint4*>(q_s[hh])[c8]=reinterpret_cast<const uint4*>(qrow+hh*512)[c8];
    $|  }
    $|  if(tid<16){row_m[tid]=sink[h0+tid];row_l[tid]=1.f;}
    $|  __syncthreads();
    $|  // Each of 8 warps owns 64 output columns (8 N-tiles of 8) -> 32 FP32 accumulators in regs.
    $|  float o[8][4]={};
    $|  const int k_grp=warp>>1, n_grp=warp&1;
    $|  const int o_col0=warp*64;
    $|  for(int jb=0;jb<n;jb+=16){
    $|    int tile_n=min(16,n-jb);
    $|    // Load up to 16 KV vectors into kv_s[16][512] using coalesced uint4 loads.
    $|    for(int idx=tid;idx<16*64;idx+=256){
    $|      int kk=idx>>6, c8=idx&63;
    $|      int j=jb+kk;
    $|      uint4 v=make_uint4(0u,0u,0u,0u);
    $|      if(j<n){
    $|        const B* src=(j<nw?window:pooled)+offsets[j];
    $|        v=__ldg(reinterpret_cast<const uint4*>(src)+c8);
    $|      }
    $|      reinterpret_cast<uint4*>(kv_s[kk])[c8]=v;
    $|    }
    $|    __syncthreads();
    $|    // QK^T: [16, 512] x [16, 512]^T via m16n8k16 BF16 MMA (4 k_grps x 2 n_grps).
    $|    float d0=0.f,d1=0.f,d2=0.f,d3=0.f;
    $|    int k_start=k_grp*128, n_start=n_grp*8;
    $|    #pragma unroll
    $|    for(int kk=0;kk<128;kk+=16){
    $|      int kc=k_start+kk;
    $|      unsigned a0=*reinterpret_cast<const unsigned*>(&q_s[gid][kc+2*tig]);
    $|      unsigned a1=*reinterpret_cast<const unsigned*>(&q_s[gid+8][kc+2*tig]);
    $|      unsigned a2=*reinterpret_cast<const unsigned*>(&q_s[gid][kc+2*tig+8]);
    $|      unsigned a3=*reinterpret_cast<const unsigned*>(&q_s[gid+8][kc+2*tig+8]);
    $|      unsigned b0=*reinterpret_cast<const unsigned*>(&kv_s[n_start+gid][kc+2*tig]);
    $|      unsigned b1=*reinterpret_cast<const unsigned*>(&kv_s[n_start+gid][kc+2*tig+8]);
    $|      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
    $|        :"+f"(d0),"+f"(d1),"+f"(d2),"+f"(d3):"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
    $|    }
    $|    s_red[k_grp][gid][n_start+2*tig]=d0;
    $|    s_red[k_grp][gid][n_start+2*tig+1]=d1;
    $|    s_red[k_grp][gid+8][n_start+2*tig]=d2;
    $|    s_red[k_grp][gid+8][n_start+2*tig+1]=d3;
    $|    __syncthreads();
    $|    // Online softmax over 16 heads (16 half-warps = 256 threads, 16 threads per head).
    $|    int sh=tid>>4, sj=tid&15;
    $|    float sc=-INFINITY;
    $|    if(sj<tile_n){
    $|      sc=(s_red[0][sh][sj]+s_red[1][sh][sj]+s_red[2][sh][sj]+s_red[3][sh][sj])*0.044194173824f;
    $|    }
    $|    float mx=sc;
    $|    #pragma unroll
    $|    for(int off=8;off;off>>=1)mx=fmaxf(mx,__shfl_xor_sync(0xffffffff,mx,off));
    $|    float m_old=row_m[sh];
    $|    float m_new=fmaxf(m_old,mx);
    $|    float alpha=expf(m_old-m_new);
    $|    float pv=sj<tile_n?expf(sc-m_new):0.f;
    $|    p_s[sh][sj]=B(pv);
    $|    float ls=pv;
    $|    #pragma unroll
    $|    for(int off=8;off;off>>=1)ls+=__shfl_xor_sync(0xffffffff,ls,off);
    $|    if(!sj){
    $|      row_m[sh]=m_new;
    $|      row_l[sh]=row_l[sh]*alpha+ls;
    $|      row_alpha[sh]=alpha;
    $|    }
    $|    __syncthreads();
    $|    // Rescale O accumulators by alpha and accumulate P[16,16] x V[16,512] via m16n8k16 BF16 MMA.
    $|    float a_lo=row_alpha[gid], a_hi=row_alpha[gid+8];
    $|    unsigned pa0=*reinterpret_cast<const unsigned*>(&p_s[gid][2*tig]);
    $|    unsigned pa1=*reinterpret_cast<const unsigned*>(&p_s[gid+8][2*tig]);
    $|    unsigned pa2=*reinterpret_cast<const unsigned*>(&p_s[gid][2*tig+8]);
    $|    unsigned pa3=*reinterpret_cast<const unsigned*>(&p_s[gid+8][2*tig+8]);
    $|    #pragma unroll
    $|    for(int nt=0;nt<8;nt++){
    $|      o[nt][0]*=a_lo; o[nt][1]*=a_lo; o[nt][2]*=a_hi; o[nt][3]*=a_hi;
    $|      int vc=o_col0+nt*8+gid;
    $|      __nv_bfloat162 bv0=make_bfloat162(kv_s[2*tig][vc],kv_s[2*tig+1][vc]);
    $|      __nv_bfloat162 bv1=make_bfloat162(kv_s[2*tig+8][vc],kv_s[2*tig+9][vc]);
    $|      unsigned vb0=*reinterpret_cast<unsigned*>(&bv0);
    $|      unsigned vb1=*reinterpret_cast<unsigned*>(&bv1);
    $|      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
    $|        :"+f"(o[nt][0]),"+f"(o[nt][1]),"+f"(o[nt][2]),"+f"(o[nt][3]):"r"(pa0),"r"(pa1),"r"(pa2),"r"(pa3),"r"(vb0),"r"(vb1));
    $|    }
    $|    __syncthreads();
    $|  }
    $|  // Normalize O by row_l[h], store to out, and apply inverse RoPE.
    $|  B* yrow=out+(long long)blockIdx.y*32768+h0*512;
    $|  float inv_lo=1.f/row_l[gid], inv_hi=1.f/row_l[gid+8];
    $|  #pragma unroll
    $|  for(int nt=0;nt<8;nt++){
    $|    int c0=o_col0+nt*8+2*tig;
    $|    yrow[gid*512+c0]=B(o[nt][0]*inv_lo);
    $|    yrow[gid*512+c0+1]=B(o[nt][1]*inv_lo);
    $|    yrow[(gid+8)*512+c0]=B(o[nt][2]*inv_hi);
    $|    yrow[(gid+8)*512+c0+1]=B(o[nt][3]*inv_hi);
    $|  }
    $|  __syncthreads();
    $|  #pragma unroll
    $|  for(int hh=warp;hh<16;hh+=8)rotate_pair(yrow+hh*512,lane,-pos,ratio>0);
    $|}
    $|OP attend_tc16(const int* t,B* q,const B* w,const B* p,const float* s,const int* sel,B* y){attend_tc16_impl<false>(t,q,w,p,s,sel,y);}
    $|OP attend_replay_tc16(const int* t,B* q,const B* w,const B* p,const float* s,const int* sel,B* y){attend_tc16_impl<true>(t,q,w,p,s,sel,y);}
    $|// Tensor Core 32-head-per-CTA MLA FlashAttention (grid_x=1, grid_y=rows, block_x=256).
    $|// All 32 rank-local heads share 1 KV load (2x less KV bandwidth than tc16),
    $|// padded kv_s[16][520] eliminates 8-way smem bank conflicts, and L1-cached __ldg(Q) cuts smem to 28.5 KiB (3 CTAs/SM).
    $|template<bool Replay>
    $|__device__ __forceinline__ void attend_tc32_impl(
    $|    const int* t,B* q,const B* window,const B* pooled,const float* sink,const int* sel,B* out){
    $|  t+=blockIdx.y*4;sel+=blockIdx.y*512;
    $|  const int h0=32*((t[0]>>20)-1),pos=t[1],ratio=t[2];
    $|  const int tid=threadIdx.x,warp=tid>>5,lane=tid&31;
    $|  const int gid=lane>>2,tig=lane&3;
    $|  const int nw=Replay?int(blockIdx.y)+1:min(pos+1,128);
    $|  const int nc=ratio?(pos+1)/ratio:0, n=nw+min(nc,512);
    $|  __shared__ int offsets[640];
    $|  __shared__ __align__(16) B kv_s[16][520];
    $|  __shared__ float s_red[4][32][16];
    $|  __shared__ __align__(16) B p_s[32][16];
    $|  __shared__ float row_m[32], row_l[32], row_alpha[32];
    $|  B* qrow=q+(long long)blockIdx.y*32768+h0*512;
    $|  FOR(j,n){
    $|    int off=j<nw?(Replay?((pos-int(blockIdx.y)+j)&1023):(gridDim.y+127>1024?(128+int(blockIdx.y)+j+128*((pos-j)/128)-pos):((j+128*((pos-j)/128))&1023))):(nc>512?sel[j-nw]:j-nw);
    $|    offsets[j]=512*off;
    $|  }
    $|  #pragma unroll
    $|  for(int hh=warp;hh<32;hh+=8)rotate_pair(qrow+hh*512,lane,pos,ratio>0);
    $|  if(tid<32){row_m[tid]=sink[h0+tid];row_l[tid]=1.f;}
    $|  __syncthreads();
    $|  // 8 warps = 2 head-groups (0..15, 16..31) x 4 col-groups (128 cols each = 16 N-tiles of 8).
    $|  float o[16][4]={};
    $|  const int h_grp=warp>>2, c_grp=warp&3;
    $|  const int q_h0=h_grp*16, k_start=c_grp*128, o_col0=c_grp*128;
    $|  const B* qa0=qrow+(q_h0+gid)*512;
    $|  const B* qa1=qrow+(q_h0+gid+8)*512;
    $|  for(int jb=0;jb<n;jb+=16){
    $|    int tile_n=min(16,n-jb);
    $|    for(int idx=tid;idx<16*64;idx+=256){
    $|      int kk=idx>>6, c8=idx&63;
    $|      int j=jb+kk;
    $|      uint4 v=make_uint4(0u,0u,0u,0u);
    $|      if(j<n){
    $|        const B* src=(j<nw?window:pooled)+offsets[j];
    $|        v=__ldg(reinterpret_cast<const uint4*>(src)+c8);
    $|      }
    $|      reinterpret_cast<uint4*>(kv_s[kk])[c8]=v;
    $|    }
    $|    __syncthreads();
    $|    // QK^T: [32, 512] x [16, 512]^T via 2 N-tiles (0..7, 8..15) per warp.
    $|    float d00=0.f,d01=0.f,d02=0.f,d03=0.f;
    $|    float d10=0.f,d11=0.f,d12=0.f,d13=0.f;
    $|    #pragma unroll
    $|    for(int kk=0;kk<128;kk+=16){
    $|      int kc=k_start+kk;
    $|      // Q was rotated in this CTA. Use coherent reads after the barrier.
    $|      unsigned a0=*reinterpret_cast<const unsigned*>(qa0+kc+2*tig);
    $|      unsigned a1=*reinterpret_cast<const unsigned*>(qa1+kc+2*tig);
    $|      unsigned a2=*reinterpret_cast<const unsigned*>(qa0+kc+2*tig+8);
    $|      unsigned a3=*reinterpret_cast<const unsigned*>(qa1+kc+2*tig+8);
    $|      unsigned b00=*reinterpret_cast<const unsigned*>(&kv_s[gid][kc+2*tig]);
    $|      unsigned b01=*reinterpret_cast<const unsigned*>(&kv_s[gid][kc+2*tig+8]);
    $|      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
    $|        :"+f"(d00),"+f"(d01),"+f"(d02),"+f"(d03):"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b00),"r"(b01));
    $|      unsigned b10=*reinterpret_cast<const unsigned*>(&kv_s[8+gid][kc+2*tig]);
    $|      unsigned b11=*reinterpret_cast<const unsigned*>(&kv_s[8+gid][kc+2*tig+8]);
    $|      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
    $|        :"+f"(d10),"+f"(d11),"+f"(d12),"+f"(d13):"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b10),"r"(b11));
    $|    }
    $|    s_red[c_grp][q_h0+gid][2*tig]=d00;
    $|    s_red[c_grp][q_h0+gid][2*tig+1]=d01;
    $|    s_red[c_grp][q_h0+gid+8][2*tig]=d02;
    $|    s_red[c_grp][q_h0+gid+8][2*tig+1]=d03;
    $|    s_red[c_grp][q_h0+gid][8+2*tig]=d10;
    $|    s_red[c_grp][q_h0+gid][8+2*tig+1]=d11;
    $|    s_red[c_grp][q_h0+gid+8][8+2*tig]=d12;
    $|    s_red[c_grp][q_h0+gid+8][8+2*tig+1]=d13;
    $|    __syncthreads();
    $|    // Online softmax over 32 heads (2 passes of 16 heads).
    $|    int sh0=tid>>4, sj=tid&15;
    $|    #pragma unroll
    $|    for(int hp=0;hp<2;hp++){
    $|      int sh=hp*16+sh0;
    $|      float sc=-INFINITY;
    $|      if(sj<tile_n){
    $|        sc=(s_red[0][sh][sj]+s_red[1][sh][sj]+s_red[2][sh][sj]+s_red[3][sh][sj])*0.044194173824f;
    $|      }
    $|      float mx=sc;
    $|      #pragma unroll
    $|      for(int off=8;off;off>>=1)mx=fmaxf(mx,__shfl_xor_sync(0xffffffff,mx,off));
    $|      float m_old=row_m[sh];
    $|      float m_new=fmaxf(m_old,mx);
    $|      float alpha=expf(m_old-m_new);
    $|      float pv=sj<tile_n?expf(sc-m_new):0.f;
    $|      p_s[sh][sj]=B(pv);
    $|      float ls=pv;
    $|      #pragma unroll
    $|      for(int off=8;off;off>>=1)ls+=__shfl_xor_sync(0xffffffff,ls,off);
    $|      if(!sj){
    $|        row_m[sh]=m_new;
    $|        row_l[sh]=row_l[sh]*alpha+ls;
    $|        row_alpha[sh]=alpha;
    $|      }
    $|    }
    $|    __syncthreads();
    $|    // Rescale O and accumulate P[32,16] x V[16,512].
    $|    float a_lo=row_alpha[q_h0+gid], a_hi=row_alpha[q_h0+gid+8];
    $|    unsigned pa0=*reinterpret_cast<const unsigned*>(&p_s[q_h0+gid][2*tig]);
    $|    unsigned pa1=*reinterpret_cast<const unsigned*>(&p_s[q_h0+gid+8][2*tig]);
    $|    unsigned pa2=*reinterpret_cast<const unsigned*>(&p_s[q_h0+gid][2*tig+8]);
    $|    unsigned pa3=*reinterpret_cast<const unsigned*>(&p_s[q_h0+gid+8][2*tig+8]);
    $|    #pragma unroll
    $|    for(int nt=0;nt<16;nt++){
    $|      o[nt][0]*=a_lo; o[nt][1]*=a_lo; o[nt][2]*=a_hi; o[nt][3]*=a_hi;
    $|      int vc=o_col0+nt*8+gid;
    $|      __nv_bfloat162 bv0=make_bfloat162(kv_s[2*tig][vc],kv_s[2*tig+1][vc]);
    $|      __nv_bfloat162 bv1=make_bfloat162(kv_s[2*tig+8][vc],kv_s[2*tig+9][vc]);
    $|      unsigned vb0=*reinterpret_cast<unsigned*>(&bv0);
    $|      unsigned vb1=*reinterpret_cast<unsigned*>(&bv1);
    $|      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
    $|        :"+f"(o[nt][0]),"+f"(o[nt][1]),"+f"(o[nt][2]),"+f"(o[nt][3]):"r"(pa0),"r"(pa1),"r"(pa2),"r"(pa3),"r"(vb0),"r"(vb1));
    $|    }
    $|    __syncthreads();
    $|  }
    $|  B* yrow=out+(long long)blockIdx.y*32768+h0*512;
    $|  float inv_lo=1.f/row_l[q_h0+gid], inv_hi=1.f/row_l[q_h0+gid+8];
    $|  #pragma unroll
    $|  for(int nt=0;nt<16;nt++){
    $|    int c0=o_col0+nt*8+2*tig;
    $|    yrow[(q_h0+gid)*512+c0]=B(o[nt][0]*inv_lo);
    $|    yrow[(q_h0+gid)*512+c0+1]=B(o[nt][1]*inv_lo);
    $|    yrow[(q_h0+gid+8)*512+c0]=B(o[nt][2]*inv_hi);
    $|    yrow[(q_h0+gid+8)*512+c0+1]=B(o[nt][3]*inv_hi);
    $|  }
    $|  __syncthreads();
    $|  #pragma unroll
    $|  for(int hh=warp;hh<32;hh+=8)rotate_pair(yrow+hh*512,lane,-pos,ratio>0);
    $|}
    $|OP attend_tc32(const int* t,B* q,const B* w,const B* p,const float* s,const int* sel,B* y){attend_tc32_impl<false>(t,q,w,p,s,sel,y);}
    $|OP attend_replay_tc32(const int* t,B* q,const B* w,const B* p,const float* s,const int* sel,B* y){attend_tc32_impl<true>(t,q,w,p,s,sel,y);}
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
    $|// Tensor Core BF16 m16n8k16 sparse index scorer: each of 8 warps scores 8 keys/iter (64 keys/CTA/iter).
    $|template<int Pitch>
    $|__device__ __forceinline__ void score_mma(const int* t,const B* q,const B* iw,const B* keys,const int* list,float* score){
    $|  const int r=blockIdx.y,n=visible(t,r),tid=threadIdx.x,warp=tid>>5,lane=tid&31;
    $|  const int gid=lane>>2,tig=lane&3;
    $|  const bool refine=gridDim.z==2 && n>8*shortlist;
    $|  const int span=refine?8*shortlist:n;
    $|  if(blockIdx.z || n<=top || blockIdx.x*64>=span)return;
    $|  __shared__ __align__(16) B q_s[32][128];
    $|  __shared__ float iw_s[32];
    $|  for(int idx=tid;idx<32*16;idx+=256){
    $|    int h=idx>>4, c8=idx&15;
    $|    reinterpret_cast<uint4*>(q_s[h])[c8]=reinterpret_cast<const uint4*>(q+(long long)r*4096+h*128)[c8];
    $|  }
    $|  if(tid<32)iw_s[tid]=float(iw[32*r+tid]);
    $|  __syncthreads();
    $|  const float w0=iw_s[gid], w1=iw_s[gid+8], w2=iw_s[16+gid], w3=iw_s[24+gid];
    $|  for(int j=blockIdx.x*64+warp*8;j<((span+7)&~7);j+=gridDim.x*64){
    $|    int base=refine?8*list[r*shortlist+j/8]:j;
    $|    int kid=base+gid;
    $|    const B* kp=(kid<n)?(keys+(long long)kid*128):nullptr;
    $|    float d00=0.f,d01=0.f,d02=0.f,d03=0.f;
    $|    float d10=0.f,d11=0.f,d12=0.f,d13=0.f;
    $|    #pragma unroll
    $|    for(int kk=0;kk<128;kk+=16){
    $|      unsigned b0=kp?__ldg(reinterpret_cast<const unsigned*>(kp+kk+2*tig)):0u;
    $|      unsigned b1=kp?__ldg(reinterpret_cast<const unsigned*>(kp+kk+2*tig+8)):0u;
    $|      unsigned a0=*reinterpret_cast<const unsigned*>(&q_s[gid][kk+2*tig]);
    $|      unsigned a1=*reinterpret_cast<const unsigned*>(&q_s[gid+8][kk+2*tig]);
    $|      unsigned a2=*reinterpret_cast<const unsigned*>(&q_s[gid][kk+2*tig+8]);
    $|      unsigned a3=*reinterpret_cast<const unsigned*>(&q_s[gid+8][kk+2*tig+8]);
    $|      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
    $|        :"+f"(d00),"+f"(d01),"+f"(d02),"+f"(d03):"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
    $|      unsigned c0=*reinterpret_cast<const unsigned*>(&q_s[16+gid][kk+2*tig]);
    $|      unsigned c1=*reinterpret_cast<const unsigned*>(&q_s[24+gid][kk+2*tig]);
    $|      unsigned c2=*reinterpret_cast<const unsigned*>(&q_s[16+gid][kk+2*tig+8]);
    $|      unsigned c3=*reinterpret_cast<const unsigned*>(&q_s[24+gid][kk+2*tig+8]);
    $|      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
    $|        :"+f"(d10),"+f"(d11),"+f"(d12),"+f"(d13):"r"(c0),"r"(c1),"r"(c2),"r"(c3),"r"(b0),"r"(b1));
    $|    }
    $|    float s_even=fmaxf(d00,0.f)*w0+fmaxf(d02,0.f)*w1+fmaxf(d10,0.f)*w2+fmaxf(d12,0.f)*w3;
    $|    float s_odd =fmaxf(d01,0.f)*w0+fmaxf(d03,0.f)*w1+fmaxf(d11,0.f)*w2+fmaxf(d13,0.f)*w3;
    $|    s_even+=__shfl_xor_sync(0xffffffff,s_even,4);
    $|    s_even+=__shfl_xor_sync(0xffffffff,s_even,8);
    $|    s_even+=__shfl_xor_sync(0xffffffff,s_even,16);
    $|    s_odd +=__shfl_xor_sync(0xffffffff,s_odd,4);
    $|    s_odd +=__shfl_xor_sync(0xffffffff,s_odd,8);
    $|    s_odd +=__shfl_xor_sync(0xffffffff,s_odd,16);
    $|    if(!gid){
    $|      int k0=base+2*tig, k1=k0+1;
    $|      score[(long long)r*Pitch+j+2*tig]=(k0<n)?s_even:-INFINITY;
    $|      score[(long long)r*Pitch+j+2*tig+1]=(k1<n)?s_odd:-INFINITY;
    $|    }
    $|  }
    $|}
    $|OP index_score_mma(const int* t,const B* q,const B* iw,const B* keys,const int* list,float* score){
    $|  score_mma<capacity>(t,q,iw,keys,list,score);
    $|}
    $|// With all keys directly addressable, 512 query rows fit the existing
    $|// scratch. Preserve the full row stride for the two-stage long path.
    $|OP index_score_direct(const int* t,const B* q,const B* iw,const B* keys,const int* list,float* score){
    $|  score_mma<8*shortlist>(t,q,iw,keys,list,score);
    $|}
    $|OP pick_direct(const int* t,const float* score,int* sel){
    $|  int r=blockIdx.y,n=visible(t,r);
    $|  if(n>top)select_keys<top>(score+r*(8*shortlist),n,sel+r*top,nullptr);
    $|}
  code
}
