///|
fn attention_tc32() -> String {
  let code =
    $|// Tensor Core 32-head-per-CTA MLA FlashAttention (grid_x=1, grid_y=rows, block_x=256).
    $|// The CTA shares KV between 32 heads. Resident holds a warp's rotated Q
    $|// across all tiles and uses the padded shared rows as matrix operands.
    $|template<bool Replay,bool Resident=false>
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
    $|  // The rotation above writes through qrow. Only read Q after the barrier.
    $|  uint4 fragments[8];
    $|  if constexpr(Resident){
    $|    #pragma unroll
    $|    for(int i=0;i<8;i++){
    $|      int c=k_start+i*16+2*tig;
    $|      fragments[i]=make_uint4(*reinterpret_cast<const unsigned*>(qa0+c),
    $|        *reinterpret_cast<const unsigned*>(qa1+c),*reinterpret_cast<const unsigned*>(qa0+c+8),
    $|        *reinterpret_cast<const unsigned*>(qa1+c+8));
    $|    }
    $|  }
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
    $|      unsigned a0,a1,a2,a3,b00,b01,b10,b11;
    $|      if constexpr(Resident){
    $|        uint4 f=fragments[kk/16];
    $|        a0=f.x;a1=f.y;a2=f.z;a3=f.w;
    $|        // Two K halves per eight keys, then repeat for keys 8..15.
    $|        unsigned addr=__cvta_generic_to_shared(&kv_s[(lane&7)+(lane>>4)*8][kc+8*((lane>>3)&1)]);
    $|        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
    $|          :"=r"(b00),"=r"(b01),"=r"(b10),"=r"(b11):"r"(addr):"memory");
    $|      }else{
    $|        a0=*reinterpret_cast<const unsigned*>(qa0+kc+2*tig);
    $|        a1=*reinterpret_cast<const unsigned*>(qa1+kc+2*tig);
    $|        a2=*reinterpret_cast<const unsigned*>(qa0+kc+2*tig+8);
    $|        a3=*reinterpret_cast<const unsigned*>(qa1+kc+2*tig+8);
    $|        b00=*reinterpret_cast<const unsigned*>(&kv_s[gid][kc+2*tig]);
    $|        b01=*reinterpret_cast<const unsigned*>(&kv_s[gid][kc+2*tig+8]);
    $|        b10=*reinterpret_cast<const unsigned*>(&kv_s[8+gid][kc+2*tig]);
    $|        b11=*reinterpret_cast<const unsigned*>(&kv_s[8+gid][kc+2*tig+8]);
    $|      }
    $|      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
    $|        :"+f"(d00),"+f"(d01),"+f"(d02),"+f"(d03):"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b00),"r"(b01));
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
    $|      unsigned vb0,vb1;
    $|      if constexpr(Resident){
    $|        // Same rows, transposed: adjacent keys now form a BF16 pair.
    $|        unsigned addr=__cvta_generic_to_shared(&kv_s[lane&15][o_col0+nt*8]);
    $|        asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
    $|          :"=r"(vb0),"=r"(vb1):"r"(addr):"memory");
    $|      }else{
    $|        int vc=o_col0+nt*8+gid;
    $|        __nv_bfloat162 bv0=make_bfloat162(kv_s[2*tig][vc],kv_s[2*tig+1][vc]);
    $|        __nv_bfloat162 bv1=make_bfloat162(kv_s[2*tig+8][vc],kv_s[2*tig+9][vc]);
    $|        vb0=*reinterpret_cast<unsigned*>(&bv0);
    $|        vb1=*reinterpret_cast<unsigned*>(&bv1);
    $|      }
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
    $|OP attend_resident(const int* t,B* q,const B* w,const B* p,const float* s,const int* sel,B* y){attend_tc32_impl<false,true>(t,q,w,p,s,sel,y);}
    $|OP attend_replay_resident(const int* t,B* q,const B* w,const B* p,const float* s,const int* sel,B* y){attend_tc32_impl<true,true>(t,q,w,p,s,sel,y);}
    $|// Single-launch Tensor Core 16-head Split-KV decode FlashAttention + last-CTA self-merge
    $|// (grid_x=2 head-groups, grid_y=rows, grid_z=4 KV splits, block_x=128 = 4 warps).
    $|// Eliminates 1,320 merge launches/step and keeps all 4 split outputs L2-resident.
    $|OP attend_tc16_fused(
    $|    const int* t,const B* q,const B* window,const B* pooled,const float* sink,
    $|    const int* sel,float* buf,unsigned* tickets,B* out){
    $|  t+=blockIdx.y*4;sel+=blockIdx.y*512;
    $|  const int h_local=16*blockIdx.x;
    $|  const int h0=32*((t[0]>>20)-1)+h_local;
    $|  const int pos=t[1],ratio=t[2];
    $|  const int tid=threadIdx.x,warp=tid>>5,lane=tid&31;
    $|  const int gid=lane>>2,tig=lane&3;
    $|  const int nw=min(pos+1,128),nc=ratio?(pos+1)/ratio:0,total=nw+min(nc,512);
    $|  const int split=blockIdx.z;
    $|  const int chunk=(total+3)>>2;
    $|  const int k_begin=split*chunk;
    $|  const int k_end=min(total,k_begin+chunk);
    $|  const int n=max(0,k_end-k_begin);
    $|  float* base=buf+(long long)((blockIdx.y*4+split)*32+h_local)*514;
    $|  __shared__ int offsets[160];
    $|  __shared__ union __align__(16) {
    $|    B q_s[16][512];
    $|    struct {
    $|      B kv_s[16][520];
    $|      float s_red[4][16][16];
    $|      B p_s[16][16];
    $|    } w;
    $|    float mult[16][4];
    $|  } smem;
    $|  __shared__ float row_m[16], row_l[16], row_alpha[16];
    $|  if(n==0){
    $|    if(tid<16){base[tid*514+512]=-INFINITY;base[tid*514+513]=0.f;}
    $|  }else{
    $|    const B* qrow=q+(long long)blockIdx.y*32768+h0*512;
    $|    for(int idx=tid;idx<16*64;idx+=128){
    $|      int hh=idx>>6, c8=idx&63;
    $|      reinterpret_cast<uint4*>(smem.q_s[hh])[c8]=__ldg(reinterpret_cast<const uint4*>(qrow+hh*512)+c8);
    $|    }
    $|    for(int i=tid;i<n;i+=128){
    $|      int j=k_begin+i;
    $|      int off=j<nw?((j+128*((pos-j)/128))&1023):(nc>512?sel[j-nw]:j-nw);
    $|      offsets[i]=512*off;
    $|    }
    $|    __syncthreads();
    $|    #pragma unroll
    $|    for(int hh=warp;hh<16;hh+=4)rotate_pair(smem.q_s[hh],lane,pos,ratio>0);
    $|    if(tid<16){row_m[tid]=-INFINITY;row_l[tid]=0.f;}
    $|    __syncthreads();
    $|    const int k_start=warp*128, o_col0=warp*128;
    $|    const B* qa0=smem.q_s[gid];
    $|    const B* qa1=smem.q_s[gid+8];
    $|    uint4 fragments[8];
    $|    #pragma unroll
    $|    for(int i=0;i<8;i++){
    $|      int c=k_start+i*16+2*tig;
    $|      fragments[i]=make_uint4(*reinterpret_cast<const unsigned*>(qa0+c),
    $|        *reinterpret_cast<const unsigned*>(qa1+c),*reinterpret_cast<const unsigned*>(qa0+c+8),
    $|        *reinterpret_cast<const unsigned*>(qa1+c+8));
    $|    }
    $|    __syncthreads();
    $|    float o[16][4]={};
    $|    for(int jb=0;jb<n;jb+=16){
    $|      int tile_n=min(16,n-jb);
    $|      for(int idx=tid;idx<16*64;idx+=128){
    $|        int kk=idx>>6, c8=idx&63;
    $|        int i=jb+kk;
    $|        uint4 v=make_uint4(0u,0u,0u,0u);
    $|        if(i<n){
    $|          int j=k_begin+i;
    $|          const B* src=(j<nw?window:pooled)+offsets[i];
    $|          v=__ldg(reinterpret_cast<const uint4*>(src)+c8);
    $|        }
    $|        reinterpret_cast<uint4*>(smem.w.kv_s[kk])[c8]=v;
    $|      }
    $|      __syncthreads();
    $|      float d00=0.f,d01=0.f,d02=0.f,d03=0.f;
    $|      float d10=0.f,d11=0.f,d12=0.f,d13=0.f;
    $|      #pragma unroll
    $|      for(int kk=0;kk<128;kk+=16){
    $|        int kc=k_start+kk;
    $|        uint4 f=fragments[kk/16];
    $|        unsigned b00,b01,b10,b11;
    $|        unsigned addr=__cvta_generic_to_shared(&smem.w.kv_s[(lane&7)+(lane>>4)*8][kc+8*((lane>>3)&1)]);
    $|        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
    $|          :"=r"(b00),"=r"(b01),"=r"(b10),"=r"(b11):"r"(addr):"memory");
    $|        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
    $|          :"+f"(d00),"+f"(d01),"+f"(d02),"+f"(d03):"r"(f.x),"r"(f.y),"r"(f.z),"r"(f.w),"r"(b00),"r"(b01));
    $|        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
    $|          :"+f"(d10),"+f"(d11),"+f"(d12),"+f"(d13):"r"(f.x),"r"(f.y),"r"(f.z),"r"(f.w),"r"(b10),"r"(b11));
    $|      }
    $|      smem.w.s_red[warp][gid][2*tig]=d00;
    $|      smem.w.s_red[warp][gid][2*tig+1]=d01;
    $|      smem.w.s_red[warp][gid+8][2*tig]=d02;
    $|      smem.w.s_red[warp][gid+8][2*tig+1]=d03;
    $|      smem.w.s_red[warp][gid][8+2*tig]=d10;
    $|      smem.w.s_red[warp][gid][8+2*tig+1]=d11;
    $|      smem.w.s_red[warp][gid+8][8+2*tig]=d12;
    $|      smem.w.s_red[warp][gid+8][8+2*tig+1]=d13;
    $|      __syncthreads();
    $|      int sh0=tid>>4, sj=tid&15;
    $|      #pragma unroll
    $|      for(int hp=0;hp<2;hp++){
    $|        int sh=hp*8+sh0;
    $|        float sc=-INFINITY;
    $|        if(sj<tile_n){
    $|          sc=(smem.w.s_red[0][sh][sj]+smem.w.s_red[1][sh][sj]+smem.w.s_red[2][sh][sj]+smem.w.s_red[3][sh][sj])*0.044194173824f;
    $|        }
    $|        float mx=sc;
    $|        #pragma unroll
    $|        for(int off=8;off;off>>=1)mx=fmaxf(mx,__shfl_xor_sync(0xffffffff,mx,off));
    $|        float m_old=row_m[sh];
    $|        float m_new=fmaxf(m_old,mx);
    $|        float alpha=(m_old==-INFINITY)?0.f:expf(m_old-m_new);
    $|        float pv=sj<tile_n?expf(sc-m_new):0.f;
    $|        smem.w.p_s[sh][sj]=B(pv);
    $|        float ls=pv;
    $|        #pragma unroll
    $|        for(int off=8;off;off>>=1)ls+=__shfl_xor_sync(0xffffffff,ls,off);
    $|        if(!sj){
    $|          row_m[sh]=m_new;
    $|          row_l[sh]=row_l[sh]*alpha+ls;
    $|          row_alpha[sh]=alpha;
    $|        }
    $|      }
    $|      __syncthreads();
    $|      float a_lo=row_alpha[gid], a_hi=row_alpha[gid+8];
    $|      unsigned pa0=*reinterpret_cast<const unsigned*>(&smem.w.p_s[gid][2*tig]);
    $|      unsigned pa1=*reinterpret_cast<const unsigned*>(&smem.w.p_s[gid+8][2*tig]);
    $|      unsigned pa2=*reinterpret_cast<const unsigned*>(&smem.w.p_s[gid][2*tig+8]);
    $|      unsigned pa3=*reinterpret_cast<const unsigned*>(&smem.w.p_s[gid+8][2*tig+8]);
    $|      #pragma unroll
    $|      for(int nt=0;nt<16;nt++){
    $|        o[nt][0]*=a_lo; o[nt][1]*=a_lo; o[nt][2]*=a_hi; o[nt][3]*=a_hi;
    $|        unsigned vb0,vb1;
    $|        unsigned addr=__cvta_generic_to_shared(&smem.w.kv_s[lane&15][o_col0+nt*8]);
    $|        asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
    $|          :"=r"(vb0),"=r"(vb1):"r"(addr):"memory");
    $|        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
    $|          :"+f"(o[nt][0]),"+f"(o[nt][1]),"+f"(o[nt][2]),"+f"(o[nt][3]):"r"(pa0),"r"(pa1),"r"(pa2),"r"(pa3),"r"(vb0),"r"(vb1));
    $|      }
    $|      __syncthreads();
    $|    }
    $|    #pragma unroll
    $|    for(int nt=0;nt<16;nt++){
    $|      int c0=o_col0+nt*8+2*tig;
    $|      base[gid*514+c0]=o[nt][0];
    $|      base[gid*514+c0+1]=o[nt][1];
    $|      base[(gid+8)*514+c0]=o[nt][2];
    $|      base[(gid+8)*514+c0+1]=o[nt][3];
    $|    }
    $|    if(tid<16){
    $|      base[tid*514+512]=row_m[tid];
    $|      base[tid*514+513]=row_l[tid];
    $|    }
    $|  }
    $|  __threadfence();
    $|  __syncthreads();
    $|  __shared__ int last;
    $|  if(tid==0)last=atomicInc(tickets+blockIdx.y*2+blockIdx.x,3)==3;
    $|  __syncthreads();
    $|  if(!last)return;
    $|  __threadfence();
    $|  if(tid<16){
    $|    int h=h_local+tid;
    $|    float m=sink[h0+tid];
    $|    float ms[4],ls[4];
    $|    #pragma unroll
    $|    for(int s=0;s<4;s++){
    $|      const float* p=buf+(long long)((blockIdx.y*4+s)*32+h)*514;
    $|      ms[s]=ld_cg(p+512); ls[s]=ld_cg(p+513);
    $|      m=fmaxf(m,ms[s]);
    $|    }
    $|    float sum=expf(sink[h0+tid]-m);
    $|    #pragma unroll
    $|    for(int s=0;s<4;s++){
    $|      float f=(ls[s]>0.f)?expf(ms[s]-m):0.f;
    $|      sum+=f*ls[s];
    $|      smem.mult[tid][s]=f;
    $|    }
    $|    float inv=1.f/sum;
    $|    #pragma unroll
    $|    for(int s=0;s<4;s++)smem.mult[tid][s]*=inv;
    $|  }
    $|  __syncthreads();
    $|  B* y=out+(long long)blockIdx.y*32768+h0*512;
    $|  #pragma unroll
    $|  for(int a=0;a<16;a++){
    $|    int h=h_local+a;
    $|    float z0=0.f,z1=0.f,z2=0.f,z3=0.f;
    $|    #pragma unroll
    $|    for(int s=0;s<4;s++){
    $|      float w=smem.mult[a][s];
    $|      if(w>0.f){
    $|        const float* p=buf+(long long)((blockIdx.y*4+s)*32+h)*514;
    $|        z0=fmaf(w,ld_cg(p+tid),z0);
    $|        z1=fmaf(w,ld_cg(p+tid+128),z1);
    $|        z2=fmaf(w,ld_cg(p+tid+256),z2);
    $|        z3=fmaf(w,ld_cg(p+tid+384),z3);
    $|      }
    $|    }
    $|    y[a*512+tid]=B(z0);
    $|    y[a*512+tid+128]=B(z1);
    $|    y[a*512+tid+256]=B(z2);
    $|    y[a*512+tid+384]=B(z3);
    $|  }
    $|  __syncthreads();
    $|  #pragma unroll
    $|  for(int hh=warp;hh<16;hh+=4)rotate_pair(y+hh*512,lane,-pos,ratio>0);
    $|}
  code
}
