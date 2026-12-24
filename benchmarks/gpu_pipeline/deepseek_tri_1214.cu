// Diagnostic H: one 32-byte descriptor on the existing connected pair.
// A single isolated generation is allowed to own this channel.
OP tri_control(const Pair* p,uint4* msg){
  int i=threadIdx.x;
  if(i<2)p->tx[i]=p->rank?make_uint4(0,0,0,0):msg[i];
  const uint4* reply=exchange_pair(p,2);
  if(p->rank && i<2)msg[i]=reply[i];
}

// I: tile-local reduction and final-arrival Gate/Up epilogue.
template<int HB>
__device__ __forceinline__ void tri_routed(
    const char* b,const Matrix* m,const int* ue,const int* count,
    const int* members,const __half* hx,float* out){
  int job=blockIdx.y, e=ue[job], branch=blockIdx.z;
  if(e<0)return;
  Matrix mat=m[3*e+branch];
  if(mat.bits!=HB)return;
  int warp=threadIdx.x/32,lane=threadIdx.x%32,g=lane/4,t=lane%4;
  __shared__ int rows[8],slots[8],offset[8];
  int n=load_members(count,members,job,branch,rows,slots,offset);
  constexpr int words=HB*4, vectors=8*words/4, lines=(vectors+31)/32;
  constexpr int pitch=1152/16*words;
  const auto tr=(const unsigned*)(b+mat.tr)+warp*80*pitch+blockIdx.x*(8*words);
  const auto x=g<n?hx+(long long)offset[g]*H+1280*warp+2*t:nullptr;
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
  for(int step=0;step<80;step+=2){
    #pragma unroll
    for(int z=0;z<2;z++){
      __syncwarp();
      #pragma unroll
      for(int i=0;i<lines;i++)if(32*i+lane<vectors)
        reinterpret_cast<uint4*>(stage[warp])[32*i+lane]=cache[z][i];
      unsigned v=a[z],w=c[z];
      if(step+2<80)issue(z,step+z+2);
      __syncwarp();
      #pragma unroll
      for(int j=0;j<8;j++){
        unsigned f[4];Packet<HB>(stage[warp]+words*j,lane).fragments(f);
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
           "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
           :"+f"(acc[j][0]),"+f"(acc[j][1]),"+f"(acc[j][2]),"+f"(acc[j][3])
           :"r"(f[0]),"r"(f[2]),"r"(f[1]),"r"(f[3]),"r"(v),"r"(w));
      }
    }
  }
  // Each warp owns one quarter of K. Reduce these four values locally
  // in the exact previous order, storing one value per routed output.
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
    out[offset[r]*1152+blockIdx.x*128+c]=v;
  }
}

template<int HB> __device__ __forceinline__ void tri_gu(
    const char* b,const Matrix* m,const int* ue,const int* count,
    const int* members,const __half* hx,float* dst,float* dense,
    const Pair* p,unsigned* tickets,__half* down){
  int j=blockIdx.y, branch=blockIdx.z, tid=threadIdx.x;
  bool shared=j>=36;
  int e=shared?384:ue[j];
  if(e<0)return;
  if(!shared){
    tri_routed<HB>(b,m,ue,count,members,hx,dst);
  }else{
    int part=j-36;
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
    unsigned last=shared?31:1;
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
      const volatile float* gp=dst+(14*r+slot*2)*1152+c;
      g_sum=gp[0];u_sum=gp[1152];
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
#define TRI_G(HB) OP tri_gate_##HB(const char* b,const Matrix* m,const int* ue,const int* ct,const int* mem,const __half* x,float* dst,float* dense,const Pair* p,unsigned* ticket,__half* down){tri_gu<HB>(b,m,ue,ct,mem,x,dst,dense,p,ticket,down);}
TRI_G(5)
TRI_G(6)
OP tri_zero(unsigned* tickets,int* ids){
  int i=blockIdx.x*256+threadIdx.x;
  if(i<333)tickets[i]=0;
  if(i<36)ids[i]=i;
}
OP tri_diff(const unsigned* a,const unsigned* b,int* result){
  int i=blockIdx.x*128+threadIdx.x;
  unsigned v=a[i];
  if(v!=b[i])atomicAdd(result,1);
  if(v)atomicAdd(result+1,1);
  atomicAdd(result+2,1);
  if((v&0x7c00u)==0x7c00u || (v&0x7c000000u)==0x7c000000u)atomicAdd(result+3,1);
}

 // J: score the same candidates and use one peer gather for all five rows.
 // One word per candidate contains its original BF16 value and local column.
OP tri_pack(const Pair* p,const B* logits,const int* ids,B* scores){
  int i=blockIdx.x*256+threadIdx.x;
  if(i<4*4040){
    unsigned col=ids[i];
    unsigned val=((const unsigned short*)logits)[(i/4040+1)*64640+col];
    ((unsigned*)(p->tx+1))[i]=col|(val<<16);
  }
  if(i<8*64640)scores[i]=B(-INFINITY);
}
OP tri_anchor(const Pair* p,const B* head_out,int* mtp_ids,const uint4** peer){
  constexpr int R=0;
  const uint4* xv=(const uint4*)head_out;
  int off=int(p->rank)*64640;
  int i=threadIdx.x, id=0;
  float best=-INFINITY;
  for(int j=i;j<64640/8;j+=256){
    uint4 xb=__ldg(xv+j);
    const B* xp=reinterpret_cast<const B*>(&xb);
    int base=j*8;
    #pragma unroll
    for(int q=0;q<8;q++){
      float v=float(xp[q]);
      if(v>best){best=v;id=base+q;}
    }
  }
  __shared__ float vals[8];__shared__ int idx[8];
  for(int d=16;d;d>>=1){
    float v=__shfl_xor_sync(0xffffffff,best,d);
    int k=__shfl_xor_sync(0xffffffff,id,d);
    if(v>best||(v==best&&k<id)){best=v;id=k;}
  }
  if(!(i&31)){vals[i>>5]=best;idx[i>>5]=id;}
  __syncthreads();
  if(i<8){
    best=vals[i];id=idx[i];
    for(int d=4;d;d>>=1){
      float v=__shfl_xor_sync(0xff,best,d);
      int k=__shfl_xor_sync(0xff,id,d);
      if(v>best||(v==best&&k<id)){best=v;id=k;}
    }
    if(!i){
      reinterpret_cast<float*>(p->tx)[0]=best;
      reinterpret_cast<int*>(p->tx)[1]=id+off;
    }
  }
  __syncthreads();
  // Fast vectorized softmax mass for draft_depth confidence (never affects greedy token IDs).
  float peak=reinterpret_cast<float*>(p->tx)[0];
  float mass=0.f;
  for(int j=i;j<64640/8;j+=256){
    uint4 xb=__ldg(xv+j);
    const B* xp=reinterpret_cast<const B*>(&xb);
    #pragma unroll
    for(int q=0;q<8;q++)mass+=__expf(float(xp[q])-peak);
  }
  mass=sum256(mass);
  if(!i)reinterpret_cast<float*>(p->tx)[2]=mass;

  const uint4* other=exchange_pair(p,4041);
  if(!i)*peer=other;
  if(!i){
    float lv=reinterpret_cast<float*>(p->tx)[0];
    int li=reinterpret_cast<int*>(p->tx)[1];
    float pv=reinterpret_cast<const float*>(other)[0];
    int pi=reinterpret_cast<const int*>(other)[1];
    mtp_ids[R+1]=(pv>lv||(pv==lv&&pi<li))?pi:li;
    float pm=reinterpret_cast<const float*>(other)[2], peak2=fmaxf(lv,pv);
    float total=mass*__expf(lv-peak2)+pm*__expf(pv-peak2);
    mtp_ids[6+R]=__float_as_int(1.f/total);
  }
}
template<int R> __device__ __forceinline__ void tri_tail(
    const Pair* p,const uint4* const* peer,const int* mtp,const B* w1,
    const __half* w2,const __half* remote,B* scores){
  int tok=mtp[R],n=blockIdx.x*64+threadIdx.x;
  __shared__ float emb[256];
  for(int j=threadIdx.x;j<256;j+=64)
    emb[j]=(tok>=0&&tok<129280)?float(w1[tok*256+j]):0.f;
  __syncthreads();
  if(n>=4040)return;
  bool local=blockIdx.y==p->rank;
  const auto data=local?p->tx:*peer;
  const unsigned word=((const unsigned*)(data+1))[(R-1)*4040+n];
  const int v=word&65535;
  const auto ptr=(const uint4*)(local?w2:remote)+(v/32)*1024+(v%32);
  float sum=0.f;
  #pragma unroll 8
  for(int i=0;i<32;i++){
    uint4 wb=__ldg(ptr+32*i);
    const __half* wp=(const __half*)&wb;
    #pragma unroll
    for(int j=0;j<8;j++)sum=fmaf(emb[i*8+j],float(wp[j]),sum);
  }
  scores[(2*(R-1)+blockIdx.y)*64640+v]=B(__uint_as_float(word&0xffff0000u)+sum);
}
#define TRI_T(R) OP tri_tail_##R(const Pair* p,const uint4*const* peer,const int* ids,const B* w1,const __half* w2,const __half* w3,B* scratch){tri_tail<R>(p,peer,ids,w1,w2,w3,scratch);}
TRI_T(1)
TRI_T(2)
TRI_T(3)
TRI_T(4)
template<int R> __device__ __forceinline__ void tri_local_impl(const B* scores,uint4* pairs){
  int off=blockIdx.y*64640;
  const auto xv=(const uint4*)(scores+((R-1)*2+blockIdx.y)*64640);
  uint4* pkt=pairs+blockIdx.y;
  int i=threadIdx.x, id=0;
  float best=-INFINITY;
  for(int j=i;j<64640/8;j+=256){
    uint4 xb=__ldg(xv+j);
    const B* xp=reinterpret_cast<const B*>(&xb);
    int base=j*8;
    #pragma unroll
    for(int q=0;q<8;q++){
      float v=float(xp[q]);
      if(v>best){best=v;id=base+q;}
    }
  }
  __shared__ float vals[8];__shared__ int idx[8];
  for(int d=16;d;d>>=1){
    float v=__shfl_xor_sync(0xffffffff,best,d);
    int k=__shfl_xor_sync(0xffffffff,id,d);
    if(v>best||(v==best&&k<id)){best=v;id=k;}
  }
  if(!(i&31)){vals[i>>5]=best;idx[i>>5]=id;}
  __syncthreads();
  if(i<8){
    best=vals[i];id=idx[i];
    for(int d=4;d;d>>=1){
      float v=__shfl_xor_sync(0xff,best,d);
      int k=__shfl_xor_sync(0xff,id,d);
      if(v>best||(v==best&&k<id)){best=v;id=k;}
    }
    if(!i){
      reinterpret_cast<float*>(pkt)[0]=best;
      reinterpret_cast<int*>(pkt)[1]=id+off;
    }
  }
  __syncthreads();
  // Fast vectorized softmax mass for draft_depth confidence (never affects greedy token IDs).
  float peak=reinterpret_cast<float*>(pkt)[0];
  float mass=0.f;
  for(int j=i;j<64640/8;j+=256){
    uint4 xb=__ldg(xv+j);
    const B* xp=reinterpret_cast<const B*>(&xb);
    #pragma unroll
    for(int q=0;q<8;q++)mass+=__expf(float(xp[q])-peak);
  }
  mass=sum256(mass);
  if(!i)reinterpret_cast<float*>(pkt)[2]=mass;

}
template<int R> __device__ __forceinline__ void tri_decide_impl(const uint4* pairs,int* mtp_ids){
  constexpr int i=0;
  if(threadIdx.x)return;
  const uint4* other=pairs+1;

  float mass=((const float*)pairs)[2];
  if(!i){
    float lv=reinterpret_cast<const float*>(pairs)[0];
    int li=reinterpret_cast<const int*>(pairs)[1];
    float pv=reinterpret_cast<const float*>(other)[0];
    int pi=reinterpret_cast<const int*>(other)[1];
    mtp_ids[R+1]=(pv>lv||(pv==lv&&pi<li))?pi:li;
    float pm=reinterpret_cast<const float*>(other)[2], peak2=fmaxf(lv,pv);
    float total=mass*__expf(lv-peak2)+pm*__expf(pv-peak2);
    mtp_ids[6+R]=__float_as_int(1.f/total);
  }
}

#define TRI_PICK(R) OP tri_local_##R(const B* s,uint4* q){tri_local_impl<R>(s,q);} OP tri_decide_##R(const uint4* p,int* ids){tri_decide_impl<R>(p,ids);}
TRI_PICK(1)
TRI_PICK(2)
TRI_PICK(3)
TRI_PICK(4)
