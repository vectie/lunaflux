// Diagnostic A/B/C extensions to the pinned six-row decode module.
// A. Keep all four original K slices and their accumulation order. A warp
// owns a 128-column tile of one slice, instead of 32 columns of all slices.

template<int HB>
__device__ __forceinline__ void abc_gu(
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
  #pragma unroll
  for(int r=0;r<2;r++)if(2*t+r<n){
    int base=((rows[2*t+r]*14+slots[2*t+r])*4+warp)*1152+blockIdx.x*128+g;
    #pragma unroll
    for(int j=0;j<8;j++){
      out[base+j*16]=acc[j][r];out[base+j*16+8]=acc[j][r+2];
    }
  }
}
#define ABC_GU(HB) OP abc_gu_##HB(const char* b,const Matrix* m,const int* ue,const int* um,const int* us,const __half* hx,float* dst){abc_gu<HB>(b,m,ue,um,us,hx,dst);}
ABC_GU(5)
ABC_GU(6)


// B. Read-only lookahead on a second capture stream. One lane issues
// bulk L2 reads, with the two blocks striped to cap in-flight traffic.
__device__ __forceinline__ void abc_touch(const char* ptr, int bytes){
  if((reinterpret_cast<unsigned long long>(ptr) & 15) || bytes<=0 || (bytes&15))return;
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;"::"l"(ptr),"r"(bytes):"memory");
}
__device__ __forceinline__ unsigned long long abc_time(){
  unsigned long long stamp;
  asm volatile("mov.u64 %0, %%globaltimer;":"=l"(stamp));
  return stamp;
}
OP abc_pf_x(const char* b,const Matrix* qa,const Matrix* kv,const Matrix* qb,
            const Pair* p,const char* ready){
  if(threadIdx.x || qa[0].bits!=10 || kv[0].bits!=10 || qb[0].bits!=10)return;
  // 350 x 16 KiB of QA/KV and the first 32 of 80 K stripes of Q-B.
  unsigned long long at=abc_time();
  for(int j=blockIdx.x;j<670;j+=gridDim.x){
    const char* src=nullptr;
    if(j<250)src=b+qa[0].tr+j*16384;
    else if(j<350)src=b+kv[0].tr+(j-250)*16384;
    else {
      int i=j-350;
      src=gridDim.x==3 ? ready+i*16384 :
        b+qb[0].tr+(i/10)*327680+int(p->rank)*163840+(i%10)*16384;
    }
    abc_touch(src,16384);
    at+=112*gridDim.x;
    while(abc_time()<at){}
  }
}
OP abc_pf_o(const char* b,const Matrix* a,const Matrix* ob,const Pair* p){
  if(threadIdx.x)return;
  int rank=int(p->rank);
  for(int j=blockIdx.x;j<768;j+=gridDim.x){
    if(j<640){
      Matrix ma=a[rank*4+j/160];
      if(ma.bits==10)abc_touch(b+ma.tr+(j%160)*16384,16384);
    }else if(ob[0].bits==10){
      abc_touch(b+ob[0].tr+rank*13107200+(j-640)*16384,16384);
    }
  }
}

// C. Eight 40-bit lane slices occupy ten 32-bit words. The last 11 bits
// of the preceding lane complete each packet, including the wrap at lane 0.
OP abc_repack(const char* b,const Matrix* m,const Pair* p,unsigned* packed){
  int w=threadIdx.x/32,l=threadIdx.x%32, x=blockIdx.x, group=blockIdx.y;
  const unsigned* src=(const unsigned*)(b+m[0].tr);
  unsigned top[8], tails[2]={};
  #pragma unroll
  for(int j=0;j<8;j++){
    int tile=int(p->rank)*1024+8*x+2*w+(j&1);
    const unsigned* q=src+((group*4+j/2)*2048+tile)*40+(l*40)/32;
    int s=(l*40)&31;
    top[j]=__funnelshift_l(q[1],q[0],s);
    unsigned tail=(q[1]>>(24-s))&255u;
    tails[j/4]|=tail<<(8*(j%4));
  }
  unsigned* out=packed+((x*4+w)*20+group)*320;
  ((uint4*)out)[l]=make_uint4(top[0],top[1],top[2],top[3]);
  ((uint4*)out)[32+l]=make_uint4(top[4],top[5],top[6],top[7]);
  ((uint2*)(out+256))[l]=make_uint2(tails[0],tails[1]);
}
struct AbcSlice {uint4 lo,hi;uint2 end;};
__device__ __forceinline__ AbcSlice abc_load(const unsigned* s,int l){
  return {__ldg((const uint4*)s+l),__ldg((const uint4*)s+32+l),__ldg((const uint2*)(s+256)+l)};
}
__device__ __forceinline__ void abc_frag(unsigned hi, unsigned tail, unsigned prev,unsigned (&v)[4]){
  unsigned a=(prev<<21)|(hi>>11);
  unsigned b=(hi<<21)|(tail<<13);
  unsigned code[8];
  #pragma unroll
  for(int j=0;j<8;j++){
    unsigned shift=j*5;
    unsigned bits=shift<32?__funnelshift_l(b,a,shift):b<<(shift-32);
    code[j]=__dp4a((bits>>16)*0x83DCD12Du,0x01010101u,0x6400u);
  }
  const unsigned scale=__half_as_ushort(__float2half_rn(0.00676727294921875f))*0x10001u;
  const unsigned bias=__half_as_ushort(__float2half_rn(-10.3828125f))*0x10001u;
  #pragma unroll
  for(int i=0;i<4;i++){
    unsigned pair=__byte_perm(code[2*i],code[2*i+1],0x5410);
    asm("fma.rn.f16x2 %0,%1,%2,%3;":"=r"(v[i]):"r"(pair),"r"(scale),"r"(bias));
  }
}
__device__ __forceinline__ void abc_mma(float (&v)[4],unsigned (&f)[4],unsigned x,unsigned y){
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
    :"+f"(v[0]),"+f"(v[1]),"+f"(v[2]),"+f"(v[3])
    :"r"(f[0]),"r"(f[2]),"r"(f[1]),"r"(f[3]),"r"(x),"r"(y));
}
OP mat_abc_qb(const char* b,const Matrix* m,const __half* hx,B* dst,const Pair* p,const unsigned* packed){
  int w=threadIdx.x/32,l=threadIdx.x%32,g=l>>2,t=l&3;
  __shared__ float red[6][128];
  const unsigned* base=packed+(blockIdx.x*4+w)*20*320;
  const __half* x=hx+min(g,5)*1280+2*t;
  float v[2][4]={};
  AbcSlice cur=abc_load(base,l);
  #pragma unroll 1
  for(int group=0;group<20;group++){
    AbcSlice nx;
    if(group<19)nx=abc_load(base+(group+1)*320,l);
    unsigned data[8]={cur.lo.x,cur.lo.y,cur.lo.z,cur.lo.w,cur.hi.x,cur.hi.y,cur.hi.z,cur.hi.w};
    #pragma unroll
    for(int k=0;k<4;k++){
      unsigned first=data[2*k],second=data[2*k+1];
      unsigned tails=(k<2?cur.end.x:cur.end.y)>>(16*(k%2));
      unsigned lo=tails&255u,hi=(tails>>8)&255u;
      unsigned prev=__shfl_sync(0xffffffffu,((first&7u)<<8)|lo|(((second&7u)<<8|hi)<<16),(l+31)&31);
      unsigned f[4],h[4];
      abc_frag(first,lo,prev&2047u,f);
      abc_frag(second,hi,prev>>16,h);
      int i=64*group+k*16;
      unsigned a=__ldg((const unsigned*)(x+i)), c=__ldg((const unsigned*)(x+i+8));
      abc_mma(v[0],f,a,c);abc_mma(v[1],h,a,c);
    }
    if(group<19)cur=nx;
  }
  #pragma unroll
  for(int j=0;j<2;j++)if(t<3){
    int c=w*32+j*16+g;
    red[2*t][c]=v[j][0];red[2*t][c+8]=v[j][2];
    red[2*t+1][c]=v[j][1];red[2*t+1][c+8]=v[j][3];
  }
  __syncthreads();
  int col=int(p->rank)*16384+blockIdx.x*128;
  for(int r=w;r<6;r+=4)
    store_wht128(red[r],(const __half*)(b+m[0].sv)+col,dst+r*32768+col);
}

// 16 warps keep the original 16 partial values in shared memory. Fold in
// original order. The only global temporary is the already-reduced row.
template<int N>
__device__ __forceinline__ void abc_reduce(const char* b,const Matrix* m,const __half* hx,float* out,const Pair* p){
  constexpr int K=(N==5120?4096:5120), steps=K/256, width=N==5120?8192:5120;
  const int warp=threadIdx.x/32,l=threadIdx.x%32,g=l/4,t=l%4;
  const int start=(N==5120?int(p->rank)*4096:0)+warp*(K/16);
  const unsigned* src=(const unsigned*)(b+m[0].tr)+((start>>4)*(N/16)+blockIdx.x*2)*40;
  const __half* x=hx+min(g,5)*width+start+2*t;
  __shared__ __align__(16) unsigned tile[16][3][80];
  __shared__ float partial[16][6][32];
  float v[2][4]={};
  auto send=[&](int j){
    if(j<steps && l<20){
      unsigned sm=__cvta_generic_to_shared(tile[warp][j%3]+4*l);
      asm volatile("cp.async.cg.shared.global [%0],[%1],16;"::"r"(sm),"l"(src+j*(N/16)*40+l*4):"memory");
    }
    asm volatile("cp.async.commit_group;":::"memory");
  };
  send(0);send(1);
  #pragma unroll 1
  for(int j=0;j<steps;j++){
    send(j+2);
    asm volatile("cp.async.wait_group 2;":::"memory");
    __syncwarp();
    const unsigned* a=tile[warp][j%3];
    Packet<10> q(a,l),s(a+40,l);
    __syncwarp();
    unsigned f[4],h[4];
    q.fragments(f);s.fragments(h);
    unsigned u=__ldg((const unsigned*)(x+j*16)),z=__ldg((const unsigned*)(x+j*16+8));
    abc_mma(v[0],f,u,z);abc_mma(v[1],h,u,z);
  }
  asm volatile("cp.async.wait_group 0;":::"memory");
  #pragma unroll
  for(int j=0;j<2;j++)if(t<3){
    int c=j*16+g;
    partial[warp][2*t][c]=v[j][0];partial[warp][2*t][8+c]=v[j][2];
    partial[warp][2*t+1][c]=v[j][1];partial[warp][2*t+1][8+c]=v[j][3];
  }
  __syncthreads();
  if(warp<6){
    float s=partial[0][warp][l];
    #pragma unroll
    for(int j=1;j<16;j++)s+=partial[j][warp][l];
    out[warp*N+blockIdx.x*32+l]=s;
  }
}
#define ABC_REDUCE(N) OP abc_reduce_##N(const char* b,const Matrix* m,const __half* hx,float* out,const Pair* p){abc_reduce<N>(b,m,hx,out,p);}
ABC_REDUCE(1280)
ABC_REDUCE(512)
ABC_REDUCE(5120)
OP mat_abc_finish(const char* b,const Matrix* m,const float* tmp,B* out){
  __shared__ float scratch[128];
  int c=blockIdx.x*128+threadIdx.x,i=blockIdx.y*gridDim.x*128+c;
  float v=wht(tmp[i],scratch);
  out[i]=B(v*(1.f/128.f)*float(((const __half*)(b+m[0].sv))[c]));
}

// Untimed arithmetic gate. Seed scratch only, never checkpoint data.
OP abc_seed(__half* x,int* ids,int* counts,int* members,int* result){
  int i=blockIdx.x*256+threadIdx.x;
  if(i<6*14*5120)x[i]=__float2half_rn(float((i*79+i/7)%401-200)/256.f);
  if(i<36){
    ids[i]=i;counts[i]=1;members[i*8]=i;
  }
  if(i<4)result[i]=0;
}
OP abc_compare(const unsigned* a,const unsigned* b,int* report,const Pair* p){
  int i=blockIdx.x*256+threadIdx.x;
  int j=i;
  if(gridDim.x==192) j=(i/8192)*16384+int(p->rank)*8192+i%8192;
  if(gridDim.x==1296) j=(i/(12*4*1152))*14*4*1152+i%(12*4*1152);
  unsigned v=a[j];
  if(v!=b[j])atomicAdd(report,1);
  if(v)atomicAdd(report+1,1);
  atomicAdd(report+2,1);
  if(gridDim.x==1296 || gridDim.x==120){
    if((v&0x7f800000u)==0x7f800000u)atomicAdd(report+3,1);
  }else{
    if((v&0x7f80u)==0x7f80u || (v&0x7f800000u)==0x7f800000u)atomicAdd(report+3,1);
  }
}
