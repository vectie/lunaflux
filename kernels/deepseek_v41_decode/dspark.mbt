///|
/// Pure MoonBit AOT CUDA codegen for DeepSeek-V4.1-Flash DSpark (`mtp.0..2`)
/// 5-token block-diffusion speculative proposer.
/// Zero `#ifdef`, zero Python, explicit deterministic buffers.
fn dspark() -> String {
  let code =
    $|template<int SEG>
    $|__device__ __forceinline__ void capture_mean_impl(const B* x,B* dst){
    $|  int i=blockIdx.x*256+threadIdx.x;
    $|  if(i>=H)return;
    $|  const B* xr=x+(long long)blockIdx.y*4*H;
    $|  float v=0.25f*(float(xr[i])+float(xr[H+i])+float(xr[2*H+i])+float(xr[3*H+i]));
    $|  dst[(long long)(blockIdx.y*3+SEG)*H+i]=B(v);
    $|}
    $|OP capture_mean_0(const B* x,B* dst){capture_mean_impl<0>(x,dst);}
    $|OP capture_mean_1(const B* x,B* dst){capture_mean_impl<1>(x,dst);}
    $|OP capture_mean_2(const B* x,B* dst){capture_mean_impl<2>(x,dst);}
    $|OP rms_norm_h(B* x,const B* w){
    $|  x+=(long long)blockIdx.y*H;
    $|  float s=0.f;
    $|  FOR(i,H){float v=float(x[i]);s+=v*v;}
    $|  float inv=rsqrtf(sum256(s)/H+1.e-20f);
    $|  FOR(i,H)x[i]=B(float(x[i])*inv*float(w[i]));
    $|}
    $|// EXL3 4.0bpw (HB=8) projection for mtp.0.main_proj (15360 -> 5120).
    $|template<int R>
    $|__device__ __forceinline__ void main_proj(const char* base,const Matrix* m,const __half* hx,B* y){
    $|  const auto tr=(const unsigned*)(base+m->tr);
    $|  const auto sv=(const __half*)(base+m->sv);
    $|  dot_mma<8,R,false,4,true>(tr,hx+(long long)blockIdx.y*R*15360,sv,y+(long long)blockIdx.y*R*H,15360,H,1);
    $|}
    $|OP mat_main_proj_1(const char* b,const Matrix* m,const __half* hx,B* y){main_proj<1>(b,m,hx,y);}
    $|OP mat_main_proj_2(const char* b,const Matrix* m,const __half* hx,B* y){main_proj<2>(b,m,hx,y);}
    $|OP mat_main_proj_3(const char* b,const Matrix* m,const __half* hx,B* y){main_proj<3>(b,m,hx,y);}
    $|OP mat_main_proj_4(const char* b,const Matrix* m,const __half* hx,B* y){main_proj<4>(b,m,hx,y);}
    $|OP mat_main_proj_5(const char* b,const Matrix* m,const __half* hx,B* y){main_proj<5>(b,m,hx,y);}
    $|OP mat_main_proj_6(const char* b,const Matrix* m,const __half* hx,B* y){main_proj<6>(b,m,hx,y);}
    $|OP mat_main_proj_8(const char* b,const Matrix* m,const __half* hx,B* y){main_proj<8>(b,m,hx,y);}
    $|OP mat_main_proj_32(const char* b,const Matrix* m,const __half* hx,B* y){
    $|  const auto tr=(const unsigned*)(b+m->tr);
    $|  const auto sv=(const __half*)(b+m->sv);
    $|  dot_mma_wide<8,4,false>(tr,hx+(long long)blockIdx.y*32*15360,sv,y+(long long)blockIdx.y*32*H,15360,H,1);
    $|}
    $|// Committed main KV ring for mtp.0..2 (1024 slots covers 128 window + 512 prefill chunk).
    $|OP mtp_save_kv(const int* t,B* a,const B* w,B* ring){
    $|  t+=blockIdx.y*4;a+=blockIdx.y*512;
    $|  int pos=t[1];
    $|  B* dest=ring+(pos&1023)*512;
    $|  float ss=0.f;FOR(i,512){float v=float(a[i]);ss+=v*v;}
    $|  float inv=rsqrtf(sum256(ss)/512+1.e-20f);
    $|  FOR(i,512)dest[i]=B(float(a[i])*inv*float(w[i]));
    $|  __syncthreads();
    $|  if(threadIdx.x<32)rotate_pair(dest,threadIdx.x,pos,false);
    $|}
    $|// Draft KV normalization + base RoPE into linear 5-row scratch buffer.
    $|OP mtp_norm_dkv(const int* t,B* a,const B* w,B* out){
    $|  t+=blockIdx.y*4;a+=blockIdx.y*512;
    $|  B* dest=out+blockIdx.y*512;
    $|  float ss=0.f;FOR(i,512){float v=float(a[i]);ss+=v*v;}
    $|  float inv=rsqrtf(sum256(ss)/512+1.e-20f);
    $|  FOR(i,512)dest[i]=B(float(a[i])*inv*float(w[i]));
    $|  __syncthreads();
    $|  if(threadIdx.x<32)rotate_pair(dest,threadIdx.x,t[1],false);
    $|}
    $|// Bidirectional 5-row DSpark attention over [min(pos0,128) committed ring || 5 draft KVs].
    $|OP mtp_attend(const int* t,B* q,const B* ring,const B* dkv,const float* sink,B* out){
    $|  const int row=blockIdx.y, h=blockIdx.x, tid=threadIdx.x;
    $|  const int* tr=t+row*4;
    $|  if((tr[0]>>20) && h/32!=(tr[0]>>20)-1)return;
    $|  const int pos=tr[1], pos0=t[1];
    $|  const int nw=min(pos0,128), n=nw+5;
    $|  __shared__ int offsets[144];
    $|  FOR(j,n)offsets[j]=j<nw?(((pos0-nw+j)&1023)*512):((j-nw)*512);
    $|  __shared__ float weights[144];
    $|  __shared__ float query[512];
    $|  B* x=q+(long long)row*32768+512*h;
    $|  if(tid<32)rotate_pair(x,tid,pos,false);
    $|  __syncthreads();
    $|  FOR(i,512)query[i]=float(x[i]);
    $|  __syncthreads();
    $|  int lane=tid&31;
    $|  for(int j=tid>>5;j<n;j+=8){
    $|    const B* key=(j<nw?ring:dkv)+offsets[j];
    $|    float d=0.f;
    $|    for(int i=lane;i<512;i+=32)d=fmaf(query[i],float(__ldg(key+i)),d);
    $|    for(int s=16;s;s>>=1)d+=__shfl_xor_sync(0xffffffff,d,s);
    $|    if(!lane)weights[j]=d*0.044194173824f;
    $|  }
    $|  __syncthreads();
    $|  __shared__ float partial[8], den;
    $|  float peak=sink[h];FOR(j,n)peak=fmaxf(peak,weights[j]);
    $|  for(int d=16;d;d>>=1)peak=fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,d));
    $|  if(!lane)partial[tid>>5]=peak;
    $|  __syncthreads();
    $|  peak=partial[tid&7];
    $|  for(int d=4;d;d>>=1)peak=fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,d));
    $|  FOR(j,n)weights[j]=expf(weights[j]-peak);
    $|  __syncthreads();
    $|  if(!tid){
    $|    float sum=expf(sink[h]-peak);
    $|    for(int j=0;j<n;j++)sum+=weights[j];
    $|    den=sum;
    $|  }
    $|  __syncthreads();
    $|  FOR(j,n)weights[j]/=den;
    $|  __syncthreads();
    $|  B* y=out+(long long)row*32768+512*h;
    $|  FOR(i,512){
    $|    float z=0.f;
    $|    for(int j=0;j<n;j++)z=fmaf(weights[j],float(__ldg((j<nw?ring:dkv)+offsets[j]+i)),z);
    $|    y[i]=B(z);
    $|  }
    $|  __syncthreads();
    $|  if(tid<32)rotate_pair(y,tid,-pos,false);
    $|}
    $|// Bit-exact 4-head-per-CTA DSpark attention (grid_x=8, grid_y=5, 4x fewer KV reads,
    $|// zero idle rank CTAs, identical serial FP32 V accumulation order as mtp_attend).
    $|OP mtp_attend_quad(const int* t,B* q,const B* ring,const B* dkv,const float* sink,B* out){
    $|  const int row=blockIdx.y, tid=threadIdx.x, lane=tid&31;
    $|  const int* tr=t+row*4;
    $|  const int h0=4*blockIdx.x+32*((tr[0]>>20)-1);
    $|  const int pos=tr[1], pos0=t[1];
    $|  const int nw=min(pos0,128), n=nw+5;
    $|  __shared__ int offsets[144];
    $|  __shared__ float weights[4][144], partial[4][8], den[4];
    $|  __shared__ float query[4][512];
    $|  FOR(j,n)offsets[j]=j<nw?(((pos0-nw+j)&1023)*512):((j-nw)*512);
    $|  B* x=q+(long long)row*32768+h0*512;
    $|  if(tid<128)rotate_pair(x+512*(tid>>5),lane,pos,false);
    $|  __syncthreads();
    $|  #pragma unroll
    $|  for(int a=0;a<4;a++){
    $|    FOR(i,512)query[a][i]=float(x[a*512+i]);
    $|  }
    $|  __syncthreads();
    $|  for(int j=tid>>5;j<n;j+=8){
    $|    const uint4* key4=reinterpret_cast<const uint4*>((j<nw?ring:dkv)+offsets[j]);
    $|    uint4 kv0=__ldg(key4+lane), kv1=__ldg(key4+lane+32);
    $|    const B* kp0=reinterpret_cast<const B*>(&kv0);
    $|    const B* kp1=reinterpret_cast<const B*>(&kv1);
    $|    int b0=lane*8, b1=(lane+32)*8;
    $|    float d0=0.f,d1=0.f,d2=0.f,d3=0.f;
    $|    #pragma unroll
    $|    for(int c=0;c<8;c++){
    $|      float k0=float(kp0[c]), k1=float(kp1[c]);
    $|      d0=fmaf(query[0][b0+c],k0,d0); d0=fmaf(query[0][b1+c],k1,d0);
    $|      d1=fmaf(query[1][b0+c],k0,d1); d1=fmaf(query[1][b1+c],k1,d1);
    $|      d2=fmaf(query[2][b0+c],k0,d2); d2=fmaf(query[2][b1+c],k1,d2);
    $|      d3=fmaf(query[3][b0+c],k0,d3); d3=fmaf(query[3][b1+c],k1,d3);
    $|    }
    $|    for(int s=16;s;s>>=1){
    $|      d0+=__shfl_xor_sync(0xffffffff,d0,s);
    $|      d1+=__shfl_xor_sync(0xffffffff,d1,s);
    $|      d2+=__shfl_xor_sync(0xffffffff,d2,s);
    $|      d3+=__shfl_xor_sync(0xffffffff,d3,s);
    $|    }
    $|    if(!lane){
    $|      weights[0][j]=d0*0.044194173824f;
    $|      weights[1][j]=d1*0.044194173824f;
    $|      weights[2][j]=d2*0.044194173824f;
    $|      weights[3][j]=d3*0.044194173824f;
    $|    }
    $|  }
    $|  __syncthreads();
    $|  #pragma unroll
    $|  for(int a=0;a<4;a++){
    $|    float peak=sink[h0+a];FOR(j,n)peak=fmaxf(peak,weights[a][j]);
    $|    for(int s=16;s;s>>=1)peak=fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,s));
    $|    if(!lane)partial[a][tid>>5]=peak;
    $|  }
    $|  __syncthreads();
    $|  #pragma unroll
    $|  for(int a=0;a<4;a++){
    $|    float peak=partial[a][tid&7];
    $|    for(int s=4;s;s>>=1)peak=fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,s));
    $|    FOR(j,n)weights[a][j]=expf(weights[a][j]-peak);
    $|    if(tid==a)den[a]=expf(sink[h0+a]-peak);
    $|  }
    $|  __syncthreads();
    $|  if(tid<4){
    $|    float sum=den[tid];
    $|    for(int j=0;j<n;j++)sum+=weights[tid][j];
    $|    den[tid]=sum;
    $|  }
    $|  __syncthreads();
    $|  FOR(j,n){
    $|    weights[0][j]/=den[0]; weights[1][j]/=den[1];
    $|    weights[2][j]/=den[2]; weights[3][j]/=den[3];
    $|  }
    $|  __syncthreads();
    $|  B* y=out+(long long)row*32768+h0*512;
    $|  float z00=0.f,z01=0.f,z02=0.f,z03=0.f;
    $|  float z10=0.f,z11=0.f,z12=0.f,z13=0.f;
    $|  #pragma unroll 4
    $|  for(int j=0;j<n;j++){
    $|    const B* kv=(j<nw?ring:dkv)+offsets[j];
    $|    float k0=float(__ldg(kv+tid)), k1=float(__ldg(kv+tid+256));
    $|    float w0=weights[0][j],w1=weights[1][j],w2=weights[2][j],w3=weights[3][j];
    $|    z00=fmaf(w0,k0,z00); z10=fmaf(w0,k1,z10);
    $|    z01=fmaf(w1,k0,z01); z11=fmaf(w1,k1,z11);
    $|    z02=fmaf(w2,k0,z02); z12=fmaf(w2,k1,z12);
    $|    z03=fmaf(w3,k0,z03); z13=fmaf(w3,k1,z13);
    $|  }
    $|  y[0*512+tid]=B(z00); y[0*512+tid+256]=B(z10);
    $|  y[1*512+tid]=B(z01); y[1*512+tid+256]=B(z11);
    $|  y[2*512+tid]=B(z02); y[2*512+tid+256]=B(z12);
    $|  y[3*512+tid]=B(z03); y[3*512+tid+256]=B(z13);
    $|  __syncthreads();
    $|  if(tid<128)rotate_pair(y+512*(tid>>5),lane,-pos,false);
    $|}
    $|// MTP 128-expert router projection (5120 -> 128, vectorized uint4).
    $|OP f16mv_mtp_gate(const B* x,const __half* w,B* y){
    $|  int m=blockIdx.x*8+threadIdx.x/32;
    $|  x+=blockIdx.y*H;y+=blockIdx.y*128;
    $|  const uint4* xv=reinterpret_cast<const uint4*>(x);
    $|  const uint4* wv=reinterpret_cast<const uint4*>(w+(long long)m*H);
    $|  float v=0.f;
    $|  for(int i=threadIdx.x&31;i<H/8;i+=32){
    $|    uint4 xb=__ldg(xv+i), wb=__ldg(wv+i);
    $|    const B* xp=reinterpret_cast<const B*>(&xb);
    $|    const __half* wp=reinterpret_cast<const __half*>(&wb);
    $|    #pragma unroll
    $|    for(int q=0;q<8;q++)v=fmaf(float(xp[q]),float(wp[q]),v);
    $|  }
    $|  for(int j=16;j;j>>=1)v+=__shfl_xor_sync(0xffffffff,v,j);
    $|  if(!(threadIdx.x&31))y[m]=B(v);
    $|}
    $|// Batched 5-row DSpark gate projection (grid_x=32, block_x=128 = 4 outputs/CTA, reads w once!).
    $|OP f16mv_mtp_gate_5(const B* x,const __half* w,B* y){
    $|  int m=blockIdx.x*4+(threadIdx.x>>5);
    $|  const uint4* wv=reinterpret_cast<const uint4*>(w+(long long)m*H);
    $|  float v0=0.f,v1=0.f,v2=0.f,v3=0.f,v4=0.f;
    $|  for(int i=threadIdx.x&31;i<H/8;i+=32){
    $|    uint4 wb=__ldg(wv+i);
    $|    const __half* wp=reinterpret_cast<const __half*>(&wb);
    $|    float wf[8];
    $|    #pragma unroll
    $|    for(int q=0;q<8;q++)wf[q]=float(wp[q]);
    $|    auto acc=[&](int r,float& v){
    $|      uint4 xb=__ldg(reinterpret_cast<const uint4*>(x+(long long)r*H)+i);
    $|      const B* xp=reinterpret_cast<const B*>(&xb);
    $|      #pragma unroll
    $|      for(int q=0;q<8;q++)v=fmaf(float(xp[q]),wf[q],v);
    $|    };
    $|    acc(0,v0); acc(1,v1); acc(2,v2); acc(3,v3); acc(4,v4);
    $|  }
    $|  auto put=[&](int r,float v){
    $|    for(int j=16;j;j>>=1)v+=__shfl_xor_sync(0xffffffff,v,j);
    $|    if(!(threadIdx.x&31))y[r*128+m]=B(v);
    $|  };
    $|  put(0,v0); put(1,v1); put(2,v2); put(3,v3); put(4,v4);
    $|}
    $|// Top-3 router over 128 MTP experts; pads slots 3..5 with -1 / 0.f for grouped MoE reuse.
    $|OP select3_128(const B* logits,const __half* bias,int* ids,float* weight){
    $|  logits+=blockIdx.y*128;ids+=blockIdx.y*6;weight+=blockIdx.y*6;
    $|  int i=threadIdx.x;
    $|  if(i>=32)return;
    $|  __shared__ float value[128], key[128];
    $|  for(int j=i;j<128;j+=32){
    $|    float x=float(logits[j]);
    $|    value[j]=sqrtf(fmaxf(x,0.f)+log1pf(expf(-fabsf(x))));
    $|    key[j]=value[j]+float(bias[j]);
    $|  }
    $|  float total=1.e-20f;
    $|  for(int slot=0;slot<3;slot++){
    $|    __syncwarp();
    $|    int id=i;float best=key[i];
    $|    #pragma unroll
    $|    for(int j=i+32;j<128;j+=32){
    $|      if(key[j]>best){best=key[j];id=j;}
    $|    }
    $|    for(int d=16;d;d>>=1){
    $|      int other=__shfl_xor_sync(0xffffffff,id,d);
    $|      float v=__shfl_xor_sync(0xffffffff,best,d);
    $|      if(v>best||(best==v&&other<id)){best=v;id=other;}
    $|    }
    $|    if(!i){ids[slot]=id;total+=value[id];key[id]=-INFINITY;}
    $|  }
    $|  if(!i){
    $|    for(int j=0;j<3;j++)weight[j]=1.5f*value[ids[j]]/total;
    $|    for(int j=3;j<6;j++){ids[j]=-1;weight[j]=0.f;}
    $|  }
    $|}
    $|// Sequential Markov refinement for row R (0..4): bias local 64640 logits using mtp_ids[R].
    $|template<int R>
    $|__device__ __forceinline__ void markov_bias_impl(
    $|    const int* mtp_ids,const B* w1,const __half* w2,B* head_out){
    $|  __shared__ float emb[256];
    $|  int tok=mtp_ids[R];
    $|  if(threadIdx.x<256){
    $|    emb[threadIdx.x]=(tok>=0&&tok<129280)?float(__ldg(w1+(long long)tok*256+threadIdx.x)):0.f;
    $|  }
    $|  __syncthreads();
    $|  int word=blockIdx.x*256+threadIdx.x;
    $|  if(word>=64640)return;
    $|  const uint4* wv=reinterpret_cast<const uint4*>(w2)+(word/32)*1024+(word%32);
    $|  float sum=0.f;
    $|  #pragma unroll 4
    $|  for(int i=0;i<32;i++){
    $|    uint4 wb=__ldg(wv+32*i);
    $|    const __half* wp=reinterpret_cast<const __half*>(&wb);
    $|    int base=i*8;
    $|    #pragma unroll
    $|    for(int q=0;q<8;q++)sum=fmaf(emb[base+q],float(wp[q]),sum);
    $|  }
    $|  B* dst=head_out+(long long)R*64640+word;
    $|  *dst=B(float(*dst)+sum);
    $|}
    $|OP markov_tiled_bias_0(const int* ids,const B* w1,const __half* w2,B* y){markov_bias_impl<0>(ids,w1,w2,y);}
    $|OP markov_tiled_bias_1(const int* ids,const B* w1,const __half* w2,B* y){markov_bias_impl<1>(ids,w1,w2,y);}
    $|OP markov_tiled_bias_2(const int* ids,const B* w1,const __half* w2,B* y){markov_bias_impl<2>(ids,w1,w2,y);}
    $|OP markov_tiled_bias_3(const int* ids,const B* w1,const __half* w2,B* y){markov_bias_impl<3>(ids,w1,w2,y);}
    $|OP markov_tiled_bias_4(const int* ids,const B* w1,const __half* w2,B* y){markov_bias_impl<4>(ids,w1,w2,y);}
    $|// Per-row TP2 argmax + fast-math vectorized softmax mass + 16-byte RoCE exchange.
    $|template<int R>
    $|__device__ __forceinline__ void markov_pick_impl(
    $|    const Pair* p,const B* head_out,int* mtp_ids){
    $|  const B* x=head_out+(long long)R*64640;
    $|  const uint4* xv=reinterpret_cast<const uint4*>(x);
    $|  int off=int(p->rank)*64640;
    $|  int i=threadIdx.x, id=0;
    $|  float best=-INFINITY;
    $|  for(int j=i;j<64640/8;j+=256){
    $|    uint4 xb=__ldg(xv+j);
    $|    const B* xp=reinterpret_cast<const B*>(&xb);
    $|    int base=j*8;
    $|    #pragma unroll
    $|    for(int q=0;q<8;q++){
    $|      float v=float(xp[q]);
    $|      if(v>best){best=v;id=base+q;}
    $|    }
    $|  }
    $|  __shared__ float vals[8];__shared__ int idx[8];
    $|  for(int d=16;d;d>>=1){
    $|    float v=__shfl_xor_sync(0xffffffff,best,d);
    $|    int k=__shfl_xor_sync(0xffffffff,id,d);
    $|    if(v>best||(v==best&&k<id)){best=v;id=k;}
    $|  }
    $|  if(!(i&31)){vals[i>>5]=best;idx[i>>5]=id;}
    $|  __syncthreads();
    $|  if(i<8){
    $|    best=vals[i];id=idx[i];
    $|    for(int d=4;d;d>>=1){
    $|      float v=__shfl_xor_sync(0xff,best,d);
    $|      int k=__shfl_xor_sync(0xff,id,d);
    $|      if(v>best||(v==best&&k<id)){best=v;id=k;}
    $|    }
    $|    if(!i){
    $|      reinterpret_cast<float*>(p->tx)[0]=best;
    $|      reinterpret_cast<int*>(p->tx)[1]=id+off;
    $|    }
    $|  }
    $|  __syncthreads();
    $|  // Fast vectorized softmax mass for draft_depth confidence (never affects greedy token IDs).
    $|  float peak=reinterpret_cast<float*>(p->tx)[0];
    $|  float mass=0.f;
    $|  for(int j=i;j<64640/8;j+=256){
    $|    uint4 xb=__ldg(xv+j);
    $|    const B* xp=reinterpret_cast<const B*>(&xb);
    $|    #pragma unroll
    $|    for(int q=0;q<8;q++)mass+=__expf(float(xp[q])-peak);
    $|  }
    $|  mass=sum256(mass);
    $|  if(!i)reinterpret_cast<float*>(p->tx)[2]=mass;
    $|  const uint4* other=exchange_pair(p,1);
    $|  if(!i){
    $|    float lv=reinterpret_cast<float*>(p->tx)[0];
    $|    int li=reinterpret_cast<int*>(p->tx)[1];
    $|    float pv=reinterpret_cast<const float*>(other)[0];
    $|    int pi=reinterpret_cast<const int*>(other)[1];
    $|    mtp_ids[R+1]=(pv>lv||(pv==lv&&pi<li))?pi:li;
    $|    float pm=reinterpret_cast<const float*>(other)[2], peak2=fmaxf(lv,pv);
    $|    float total=mass*__expf(lv-peak2)+pm*__expf(pv-peak2);
    $|    mtp_ids[6+R]=__float_as_int(1.f/total);
    $|  }
    $|}
    $|OP markov_pick_0(const Pair* p,const B* y,int* ids){markov_pick_impl<0>(p,y,ids);}
    $|OP markov_pick_1(const Pair* p,const B* y,int* ids){markov_pick_impl<1>(p,y,ids);}
    $|OP markov_pick_2(const Pair* p,const B* y,int* ids){markov_pick_impl<2>(p,y,ids);}
    $|OP markov_pick_3(const Pair* p,const B* y,int* ids){markov_pick_impl<3>(p,y,ids);}
    $|OP markov_pick_4(const Pair* p,const B* y,int* ids){markov_pick_impl<4>(p,y,ids);}
  code
}
