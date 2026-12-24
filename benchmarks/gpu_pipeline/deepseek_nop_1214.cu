// N: keep the four-way schedule and its exact FP32 reduction order.
template<int HB> __device__ __forceinline__ void nop_decode(unsigned mine,int lane,unsigned (&out)[4]){
  constexpr int span=4*HB;
  int pos=lane*span+HB/2-16;
  int word=pos>>5;
  unsigned a=__shfl_sync(0xffffffff,mine,word<0?span-1:word);
  unsigned b=__shfl_sync(0xffffffff,mine,word+1);
  // Last of eight overlapping 16-bit fields ends at a lane boundary.
  int end=(pos&31)+span-HB/2+16;
  unsigned long long pair=(static_cast<unsigned long long>(a)<<32)|b;
  unsigned long long bits=pair>>(64-end);
  #pragma unroll
  for(int i=0;i<4;i++){
    constexpr unsigned ones=0x01010101u, mul=0x83DCD12Du;
    unsigned x=(bits>>(span-(2*i+1)*HB/2))&65535u;
    unsigned y=(bits>>(span-(2*i+2)*HB/2))&65535u;
    unsigned lo=__dp4a(x*mul,ones,0x6400u),hi=__dp4a(y*mul,ones,0x6400u);
    unsigned packed=__byte_perm(lo,hi,0x5410);
    unsigned scale=__half_as_ushort(__float2half_rn(0.00676727294921875f))*0x10001u;
    unsigned bias=__half_as_ushort(__float2half_rn(-10.3828125f))*0x10001u;
    asm("fma.rn.f16x2 %0,%1,%2,%3;":"=r"(out[i]):"r"(packed),"r"(scale),"r"(bias));
  }
}
template<int HB>
__device__ __forceinline__ void nop_routed(
    const char* b,const Matrix* m,const int* ue,const int* count,
    const int* members,const __half* hx,float* out){
  int job=blockIdx.y>>2, part=blockIdx.y&3, e=ue[job], branch=blockIdx.z;
  if(e<0)return;
  Matrix mat=m[3*e+branch];
  if(mat.bits!=HB)return;
  int warp=threadIdx.x/32,lane=threadIdx.x%32,g=lane/4,t=lane%4;
  __shared__ int rows[8],slots[8],offset[8];
  int n=load_members(count,members,job,branch,rows,slots,offset);
  constexpr int words=HB*4, vectors=8*words/4, lines=(vectors+31)/32;
  constexpr int pitch=1152/16*words;
  const auto tr=(const unsigned*)(b+mat.tr)+(part*80+warp*20)*pitch+blockIdx.x*(8*words);
  const auto x=g<n?hx+(long long)offset[g]*H+1280*part+320*warp+2*t:nullptr;
  __shared__ __align__(16) unsigned stage[4][8*words];
  unsigned long long cold,hot;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;":"=l"(cold));
  asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;":"=l"(hot));
  uint4 cache[2][lines];
  unsigned a[2],c[2];
  auto issue=[&](int z,int k){
    #pragma unroll
    for(int i=0;i<lines;i++)if(32*i+lane<vectors){
      auto &v=cache[z][i];
      asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3},[%4],%5;"
         :"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"l"(tr+k*pitch+4*(i*32+lane)),"l"(cold));
    }
    a[z]=c[z]=0;
    if(x){
      asm volatile("ld.global.L2::cache_hint.u32 %0,[%1],%2;":"=r"(a[z]):"l"(x+16*k),"l"(hot));
      asm volatile("ld.global.L2::cache_hint.u32 %0,[%1],%2;":"=r"(c[z]):"l"(x+16*k+8),"l"(hot));
    }
  };
  float acc[8][4]={};
  issue(0,0);issue(1,1);
  #pragma unroll 1
  for(int step=0;step<20;step+=2){
    #pragma unroll
    for(int z=0;z<2;z++){
      __syncwarp();
      #pragma unroll
      for(int i=0;i<lines;i++)if(32*i+lane<vectors)
        reinterpret_cast<uint4*>(stage[warp])[32*i+lane]=cache[z][i];
      unsigned v=a[z],w=c[z];
      if(step+2<20)issue(z,step+z+2);
      __syncwarp();
      // One shared load per compressed word. Distribute window pairs via
      // register shuffles and align the low end of each group once.
      unsigned chunk[8];
      #pragma unroll
      for(int j=0;j<8;j++)chunk[j]=lane<words?stage[warp][words*j+lane]:0u;
      #pragma unroll
      for(int j=0;j<8;j++){
        unsigned f[4];nop_decode<HB>(chunk[j],lane,f);
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
           "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
           :"+f"(acc[j][0]),"+f"(acc[j][1]),"+f"(acc[j][2]),"+f"(acc[j][3])
           :"r"(f[0]),"r"(f[2]),"r"(f[1]),"r"(f[3]),"r"(v),"r"(w));
      }
    }
  }
  // Store by logical row instead of by expert. Another CTA owns the activation.
  __shared__ float z[4][6][128];
  #pragma unroll
  for(int r=0;r<2;r++)if(2*t+r<n){
    #pragma unroll
    for(int j=0;j<8;j++){
      z[warp][2*t+r][16*j+g]=acc[j][r];
      z[warp][2*t+r][16*j+8+g]=acc[j][r+2];
    }
  }
  __syncthreads();
  for(int r=0;r<n;r++){
    int c=threadIdx.x;
    float v=z[0][r][c]+z[1][r][c]+z[2][r][c]+z[3][r][c];
    out[(offset[r]*4+part)*1152+blockIdx.x*128+c]=v;
  }
}

template<int HB> __device__ __forceinline__ void nop_gu(
    const char* b,const Matrix* m,const int* ue,const int* count,
    const int* members,const __half* hx,float* dst,float* dense,
    const Pair* p,unsigned* tickets,__half* down){
  int j=blockIdx.y>>2, branch=blockIdx.z, tid=threadIdx.x;
  bool shared=j>=36;
  int e=shared?384:ue[j];
  if(e<0)return;
  if(!shared){
    nop_routed<HB>(b,m,ue,count,members,hx,dst);
  }else{
    int part=blockIdx.y-144;
    constexpr int k=H/16,n=1152;
    auto tr=(const unsigned*)(b+m[3*384+branch].tr)+part*k*n*10/64;
    auto x=hx+(12+branch)*H+part*k;
    auto out=(B*)(dense+(branch*16+part)*n);
    dot_mma<10,6,true>(tr,x,nullptr,out,k,n,14*16,0,32*n,n);
  }
  __threadfence();
  __syncthreads();
  __shared__ int final_tile;
  if(tid==0){
    unsigned last=shared?31:7;
    final_tile=atomicInc(tickets+(shared?36:j)*9+blockIdx.x,last)==last;
  }
  __syncthreads();
  if(!final_tile)return;
  __threadfence();
  __shared__ float scratch[128];
  const int shift=int(p->rank)*1152;
  const int c=blockIdx.x*128+tid;
  const int n=shared?6:count[j];
  for(int h=0;h<n;h++){
    int pick=shared?6*h:members[j*8+h];
    int r=pick/6, slot=shared?6:pick%6;
    float g_sum=0.f,u_sum=0.f;
    if(shared){
      const volatile float* gp=dense+(r*32)*1152+c;
      #pragma unroll
      for(int s=0;s<16;s++){g_sum+=gp[s*1152];u_sum+=gp[(s+16)*1152];}
    }else{
      const volatile float* gp=dst+(14*r+slot*2)*4*1152+c;
      g_sum=gp[0]+gp[1152]+gp[2304]+gp[3456];
      u_sum=gp[4608]+gp[5760]+gp[6912]+gp[8064];
    }
  Matrix d0=m[3*e+0], d1=m[3*e+1], d2=m[3*e+2];
  float gv=wht(g_sum,scratch);
  float g=fminf(10.f,float(B((gv*(1.f/128.f))*float(reinterpret_cast<const __half*>(b+d0.sv)[shift+c]))));
  float uv=wht(u_sum,scratch);
  float u=fminf(10.f,fmaxf(-10.f,float(B((uv*(1.f/128.f))*float(reinterpret_cast<const __half*>(b+d1.sv)[shift+c])))));
  float a=float(B(g*sig(g)*u));
  float v=a*float(reinterpret_cast<const __half*>(b+d2.su)[shift+c]);
  down[(long long)(r*7+slot)*1152+c]=__float2half_rn(wht(v,scratch));
  }
}
// Two counters beyond the 333 arrival tickets count active expert jobs.
// The same code runs in the control and the changed kernel.
#define NOP_GATE(NAME,FUNC,HB) OP NAME##HB(const char* b,const Matrix* m,const int* ue,const int* ct,const int* mem,const __half* x,float* dst,float* dense,const Pair* p,unsigned* ticket,__half* down){\
 if(!blockIdx.x && !blockIdx.z && blockIdx.y<144 && !(blockIdx.y&3) && !threadIdx.x && ue[blockIdx.y>>2]>=0)atomicAdd(ticket+333+HB-5,1u);\
 FUNC<HB>(b,m,ue,ct,mem,x,dst,dense,p,ticket,down);}
NOP_GATE(nop_gate_,nop_gu,5)
NOP_GATE(nop_gate_,nop_gu,6)
NOP_GATE(nop_ref_,klm_gu,5)
NOP_GATE(nop_ref_,klm_gu,6)


// O: 160 independent K=128 tiles. Each CTA computes all three groups
// of eight coefficients. The last block finishes all six rows; one warp
// per row, no cross-SM spin or host synchronization.
OP mix_nop_coef(const B* x,const uint2* fn,const float* base,const float* scale,
                float* partial,unsigned* ticket,float* result){
  int lane=threadIdx.x&31, warp=threadIdx.x>>5;
  int r=lane>>2,c=lane&3, part=blockIdx.x;
  if(warp<3){
    float d0=0,d1=0,d2=0,d3=0,sq=0;
    const B* a=x+(r<6?r:0)*(4*H)+part*128+c*2;
    const uint2* q=fn+(warp*1280+part*8)*32+lane;
    #pragma unroll
    for(int j=0;j<8;j++){
      uint2 u=q[j*32];
      unsigned b0=r<6?*reinterpret_cast<const unsigned*>(a+16*j):0;
      unsigned b1=r<6?*reinterpret_cast<const unsigned*>(a+16*j+8):0;
      if(!warp){
        float s0=__uint_as_float(b0<<16),s1=__uint_as_float(b0&0xffff0000);
        float s2=__uint_as_float(b1<<16),s3=__uint_as_float(b1&0xffff0000);
        sq+=s0*s0+s1*s1+s2*s2+s3*s3;
      }
      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
          :"+f"(d0),"+f"(d1),"+f"(d2),"+f"(d3):"r"(u.x),"r"(0u),"r"(u.y),"r"(0u),"r"(b0),"r"(b1));
    }
    float* tile=partial+part*6*32;
    if(c<3){tile[64*c+warp*8+r]=d0;tile[64*c+32+warp*8+r]=d1;}
    if(!warp){
      sq+=__shfl_xor_sync(0xffffffff,sq,1);
      sq+=__shfl_xor_sync(0xffffffff,sq,2);
      if(!c && r<6)tile[32*r+24]=sq;
    }
  }
  __threadfence();
  __syncthreads();
  __shared__ int last;
  if(threadIdx.x==0)last=atomicInc(ticket,159)==159;
  __syncthreads();
  if(!last)return;
  __threadfence();
  float t[8]={};
  if(lane<25){
    const volatile float* a=partial+32*warp+lane;
    #pragma unroll 2
    for(int j=0;j<160;j+=8){
      #pragma unroll
      for(int l=0;l<8;l++)t[l]+=a[(j+l)*192];
    }
  }
  float z=((t[0]+t[1])+(t[2]+t[3]))+((t[4]+t[5])+(t[6]+t[7]));
  float ss=__shfl_sync(0xffffffff,z,24);
  float inv=rsqrtf(ss/(4*H)+1.e-20f);
  float* row=result+25*warp;
  if(lane==24)row[24]=ss;
  if(lane<24){
    z=z*inv*scale[lane<4?0:lane<8?1:2]+base[lane];
    if(lane<8)row[lane]=lane<4?sig(z)+1.e-6f:2.f*sig(z);
  }
  float v=__shfl_sync(0xffffffff,z,(lane&15)+8);
  float peak=fmaxf(v,__shfl_xor_sync(0xffffffff,v,2));
  peak=fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,1));
  v=expf(v-peak);
  float den=v+__shfl_xor_sync(0xffffffff,v,2);
  den+=__shfl_xor_sync(0xffffffff,den,1);
  v=__fdividef(v,den)+1.e-6f;
  #pragma unroll 2
  for(int k=0;k<39;k++){
    int stride=(k&1)?1:4;
    den=v+__shfl_xor_sync(0xffffffff,v,2*stride);
    den+=__shfl_xor_sync(0xffffffff,den,stride);
    v=__fdividef(v,den+1.e-6f);
  }
  if(lane<16)row[8+lane]=v;
}

// P: partition the KV list, keeping the current BF16 layout and RoPE.
// Each chunk writes its peak, unnormalized sum and FP32 value numerator.
OP attend_nop_chunk(const int* t,B* q,const B* window,const B* pooled,const float* sink,const int* sel,float* tmp){
  t+=blockIdx.y*4;sel+=blockIdx.y*512;
  const int h0=4*blockIdx.x+32*((t[0]>>20)-1),pos=t[1],ratio=t[2];
  const int tid=threadIdx.x,lane=tid&31;
  const int nw=min(pos+1,128),nc=ratio?(pos+1)/ratio:0,total=nw+min(nc,512);
  const int split=blockIdx.z, n=(total+3-split)/4;
  int keyWindow=(nw+3-split)/4;
  float* stage=tmp+((blockIdx.y*8+blockIdx.x)*4+split)*2080;
  __shared__ int offsets[160];
  __shared__ float weights[4][164],partial[4][8],peak4[4];
  __shared__ float query[4][512];
  __shared__ B x[2048];
  const B* src=q+(long long)blockIdx.y*32768+h0*512;
  FOR(u,2048)x[u]=src[u];
  FOR(i,n){
    int j=i*4+split;
    offsets[i]=512*(j<nw?((j+128*((pos-j)/128))&1023):(nc>512?sel[j-nw]:j-nw));
  }
  __syncthreads();
  if(tid<128)rotate_pair(x+512*(tid>>5),lane,pos,ratio>0);
  __syncthreads();
  #pragma unroll
  for(int a=0;a<4;a++){
    FOR(i,512)query[a][i]=float(x[a*512+i]);
  }
  __syncthreads();
  for(int j=tid>>5;j<n;j+=8){
    const uint4* key4=reinterpret_cast<const uint4*>((j<keyWindow?window:pooled)+offsets[j]);
    uint4 kv0=__ldg(key4+lane), kv1=__ldg(key4+lane+32);
    const B* kp0=reinterpret_cast<const B*>(&kv0);
    const B* kp1=reinterpret_cast<const B*>(&kv1);
    int b0=lane*8, b1=(lane+32)*8;
    float d0=0.f,d1=0.f,d2=0.f,d3=0.f;
    #pragma unroll
    for(int c=0;c<8;c++){
      float k0=float(kp0[c]), k1=float(kp1[c]);
      d0=fmaf(query[0][b0+c],k0,d0); d0=fmaf(query[0][b1+c],k1,d0);
      d1=fmaf(query[1][b0+c],k0,d1); d1=fmaf(query[1][b1+c],k1,d1);
      d2=fmaf(query[2][b0+c],k0,d2); d2=fmaf(query[2][b1+c],k1,d2);
      d3=fmaf(query[3][b0+c],k0,d3); d3=fmaf(query[3][b1+c],k1,d3);
    }
    for(int s=16;s;s>>=1){
      d0+=__shfl_xor_sync(0xffffffff,d0,s);
      d1+=__shfl_xor_sync(0xffffffff,d1,s);
      d2+=__shfl_xor_sync(0xffffffff,d2,s);
      d3+=__shfl_xor_sync(0xffffffff,d3,s);
    }
    if(!lane){
      weights[0][j]=d0*0.044194173824f;
      weights[1][j]=d1*0.044194173824f;
      weights[2][j]=d2*0.044194173824f;
      weights[3][j]=d3*0.044194173824f;
    }
  }
  __syncthreads();
  #pragma unroll
  for(int a=0;a<4;a++){
    float peak=sink[h0+a];FOR(j,n)peak=fmaxf(peak,weights[a][j]);
    for(int s=16;s;s>>=1)peak=fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,s));
    if(!lane)partial[a][tid>>5]=peak;
  }
  __syncthreads();
  #pragma unroll
  for(int a=0;a<4;a++){
    float peak=partial[a][tid&7];
    for(int s=4;s;s>>=1)peak=fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,s));
    FOR(j,n)weights[a][j]=expf(weights[a][j]-peak);
    if(!tid)peak4[a]=peak;
  }
  __syncthreads();
  int h=tid>>5;
  if(h<4){
    float sum=0;
    for(int j=lane;j<n;j+=32)sum+=weights[h][j];
    for(int d=16;d;d>>=1)sum+=__shfl_xor_sync(0xffffffff,sum,d);
    if(!lane){stage[2048+h]=peak4[h];stage[2052+h]=sum;}
  }
  float* y=stage;
  float z00=0.f,z01=0.f,z02=0.f,z03=0.f;
  float z10=0.f,z11=0.f,z12=0.f,z13=0.f;
  #pragma unroll 16
  for(int j=0;j<n;j++){
    const B* kv=(j<keyWindow?window:pooled)+offsets[j];
    unsigned qv=__ldg(reinterpret_cast<const unsigned*>(kv)+tid);
    float k0=__uint_as_float(qv<<16),k1=__uint_as_float(qv&0xffff0000u);
    float w0=weights[0][j],w1=weights[1][j],w2=weights[2][j],w3=weights[3][j];
    z00=fmaf(w0,k0,z00); z10=fmaf(w0,k1,z10);
    z01=fmaf(w1,k0,z01); z11=fmaf(w1,k1,z11);
    z02=fmaf(w2,k0,z02); z12=fmaf(w2,k1,z12);
    z03=fmaf(w3,k0,z03); z13=fmaf(w3,k1,z13);
  }
  y[0*512+tid*2]=z00; y[0*512+tid*2+1]=z10;
  y[1*512+tid*2]=z01; y[1*512+tid*2+1]=z11;
  y[2*512+tid*2]=z02; y[2*512+tid*2+1]=z12;
  y[3*512+tid*2]=z03; y[3*512+tid*2+1]=z13;
}

OP attend_nop_join(const int* t,const float* tmp,const float* sink,B* out){
  t+=4*blockIdx.y;
  int tid=threadIdx.x;
  int first=4*blockIdx.x+32*((t[0]>>20)-1);
  const float* all=tmp+(blockIdx.y*8+blockIdx.x)*4*2080;
  __shared__ float mult[4][4];
  if(tid<4){
    float peak=sink[first+tid];
    for(int r=0;r<4;r++)peak=fmaxf(peak,all[2080*r+2048+tid]);
    float sum=expf(sink[first+tid]-peak);
    for(int r=0;r<4;r++){
      float factor=expf(all[2080*r+2048+tid]-peak);
      sum+=factor*all[2080*r+2052+tid];
      mult[tid][r]=factor;
    }
    for(int r=0;r<4;r++)mult[tid][r]/=sum;
  }
  __syncthreads();
  B* y=out+(long long)blockIdx.y*32768+first*512;
  FOR(i,2048){
    float acc=0.f;
    #pragma unroll
    for(int r=0;r<4;r++)acc=fmaf(all[r*2080+i],mult[i>>9][r],acc);
    y[i]=B(acc);
  }
  __syncthreads();
  if(tid<128)rotate_pair(y+512*(tid>>5),tid&31,-t[1],t[2]>0);
}


// Readiness tests use the active weights and synthetic activations.
OP nop_seed(int* meta,B* x,B* kv,int* sel,float* sink,unsigned* ctr,
            unsigned* ticket,unsigned* report,const Pair* p){
  int i=blockIdx.x*256+threadIdx.x;
  if(i<6*32768)x[i]=B(float((i*79+i/7)%401-200)/256.f);
  if(i<1024*512)kv[i]=B(float((i*37+i/11)%433-216)/256.f);
  if(i<6*512)sel[i]=i%512;
  if(i<64)sink[i]=float(i%11)*.125f;
  if(i<12)report[i]=0;
  if(i<6){
    int pos[6]={0,1,127,128,512,4095};
    meta[4*i]=(1+int(p->rank))<<20;
    meta[4*i+1]=pos[i];meta[4*i+2]=4;meta[4*i+3]=6;
  }
  if(!i){*ctr=0;ticket[333]=ticket[334]=0;}
}
template<int Mode>__device__ __forceinline__ void nop_err(unsigned* stats,float a,float b){
  int t=threadIdx.x;
  unsigned* r=stats+4*Mode;
  float d=fabsf(a-b);
  if(!isfinite(d))atomicAdd(r+3,1u);
  if(d>0)atomicMax(r,__float_as_uint(d));
  float ss=sum256(d*d), ref=sum256(a*a);
  if(!t){atomicAdd((float*)(r+1),ss);atomicAdd((float*)(r+2),ref);}
}
OP nop_gate_check(const __half* a,const __half* b,unsigned* stats){
  int i=blockIdx.x*256+threadIdx.x;
  nop_err<0>(stats,float(a[i]),float(b[i]));
}
OP nop_mix_check(const float* a,const float* b,unsigned* stats){
  int i=threadIdx.x;
  bool valid=i<150 && i%25!=24;
  nop_err<1>(stats,valid?a[i]:0.f,valid?b[i]:0.f);
}
OP nop_attn_check(const B* a,const B* b,unsigned* stats,const Pair* p){
  int i=blockIdx.x*256+threadIdx.x;
  int j=i%16384+(i/16384)*32768+16384*int(p->rank);
  nop_err<2>(stats,float(a[j]),float(b[j]));
}
OP nop_reset(unsigned* ticket){
  if(!threadIdx.x)ticket[333]=ticket[334]=0;
}
