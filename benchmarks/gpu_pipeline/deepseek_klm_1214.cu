// K. Split a 5120-column dot into four independent 1280-column blocks.
// Four warps within each block each perform twenty k16 iterations.
template<int HB>
__device__ __forceinline__ void klm_routed(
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

template<int HB> __device__ __forceinline__ void klm_gu(
    const char* b,const Matrix* m,const int* ue,const int* count,
    const int* members,const __half* hx,float* dst,float* dense,
    const Pair* p,unsigned* tickets,__half* down){
  int j=blockIdx.y>>2, branch=blockIdx.z, tid=threadIdx.x;
  bool shared=j>=36;
  int e=shared?384:ue[j];
  if(e<0)return;
  if(!shared){
    klm_routed<HB>(b,m,ue,count,members,hx,dst);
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
#define KLM_G(HB) OP klm_gate_##HB(const char* b,const Matrix* m,const int* ue,const int* ct,const int* mem,const __half* x,float* dst,float* dense,const Pair* p,unsigned* ticket,__half* down){klm_gu<HB>(b,m,ue,ct,mem,x,dst,dense,p,ticket,down);}
KLM_G(5)
KLM_G(6)

// 189 blocks x 256 elements cover six rows of seven 1152-element vectors.
OP klm_error(const __half* ref,const __half* test,unsigned* metrics){
  int i=blockIdx.x*256+threadIdx.x;
  float r=float(ref[i]), y=float(test[i]);
  float err=fabsf(r-y);
  if(!isfinite(err)) atomicAdd(metrics+3,1u);
  if(err>0.f) atomicMax(metrics,__float_as_uint(err));
  float d2=sum256(err*err);
  float r2=sum256(r*r);
  if(!threadIdx.x){
    atomicAdd((float*)(metrics+1),d2);
    atomicAdd((float*)(metrics+2),r2);
  }
}

// M. Keep a full anchor. Pick one base-score winner per 128-column
// segment in each of the four tail rows. Keep the two ranks independent
// until the normal 16-byte maximum / confidence exchange.
OP klm_rows(const uint4* blocked,uint4* rows){
  int i=blockIdx.x*256+threadIdx.x;
  int row=i/32, v=i%32;
  if(row<64640) rows[i]=blocked[(row/32)*1024+v*32+(row%32)];
}
__device__ __forceinline__ void klm_winner(float &best,int &id,float v,int j){
  if(v>best || (v==best && j<id)){best=v;id=j;}
}
__device__ __forceinline__ void klm_vote(float &best,int &id){
  #pragma unroll
  for(int s=16;s;s>>=1){
    float v=__shfl_xor_sync(0xffffffff,best,s);
    int j=__shfl_xor_sync(0xffffffff,id,s);
    klm_winner(best,id,v,j);
  }
}
OP klm_nominate(const B* logits,int* ids){
  int row=blockIdx.y, group=blockIdx.x*8+threadIdx.x/32,lane=threadIdx.x&31;
  if(group>=505)return;
  const B* base=logits+(row+1)*64640+128*group;
  float best=-INFINITY;int id=128;
  #pragma unroll
  for(int j=lane;j<128;j+=32) klm_winner(best,id,float(base[j]),j);
  klm_vote(best,id);
  if(!lane)ids[row*505+group]=128*group+(id<128?id:0);
}
template<int R> __device__ __forceinline__ void klm_correct(
    const int* mtp,const B* w1,const uint4* rows,const B* logits,const int* ids,B* out){
  int k=blockIdx.x*8+threadIdx.x/32,lane=threadIdx.x&31;
  if(k>=505)return;
  int tok=mtp[R],v=ids[(R-1)*505+k];
  uint4 a=(tok>=0 && tok<129280)?reinterpret_cast<const uint4*>(w1)[tok*32+lane]:make_uint4(0,0,0,0);
  uint4 b=rows[v*32+lane];
  float s=0;
  #pragma unroll
  for(int j=0;j<8;j++)s=fmaf(float(reinterpret_cast<B*>(&a)[j]),float(reinterpret_cast<__half*>(&b)[j]),s);
  #pragma unroll
  for(int d=16;d;d>>=1)s+=__shfl_xor_sync(0xffffffff,s,d);
  if(!lane)out[k]=B(float(logits[R*64640+v])+s);
}
template<int R> __device__ __forceinline__ void klm_choose(
    const Pair* p,const B* scores,const int* ids,int* mtp){
  int i=threadIdx.x,lane=i&31;
  float best=-INFINITY, a=float(scores[i]), b=(i+256<505)?float(scores[i+256]):-INFINITY;
  int id=64640;
  const int* cand=ids+(R-1)*505;
  klm_winner(best,id,a,cand[i]);
  if(i+256<505)klm_winner(best,id,b,cand[i+256]);
  klm_vote(best,id);
  __shared__ float maxima[8];__shared__ int columns[8];
  if(!lane){maxima[i>>5]=best;columns[i>>5]=id;}
  __syncthreads();
  best=maxima[lane&7];id=columns[lane&7];
  klm_vote(best,id);
  float mass=sum256(__expf(a-best)+__expf(b-best));
  id+=int(p->rank)*64640;
  if(!i)p->tx[0]=make_uint4(__float_as_uint(best),id,__float_as_uint(mass),0);
  const uint4* rx=exchange_pair(p,1);
  if(!i){
    uint4 peer=rx[0];
    float v=__uint_as_float(peer.x),peak=fmaxf(v,best);
    float z=mass*__expf(best-peak)+__uint_as_float(peer.z)*__expf(v-peak);
    klm_winner(best,id,v,int(peer.y));
    mtp[R+1]=id;mtp[6+R]=__float_as_int(1.f/z);
  }
}
#define KLM_TAIL(R) \
 OP klm_tail_##R(const int* mtp,const B* w1,const uint4* w2,const B* y,const int* ids,B* tmp){klm_correct<R>(mtp,w1,w2,y,ids,tmp);} \
 OP klm_pick_##R(const Pair* p,const B* tmp,const int* ids,int* mtp){klm_choose<R>(p,tmp,ids,mtp);}
KLM_TAIL(1)
KLM_TAIL(2)
KLM_TAIL(3)
KLM_TAIL(4)
