// Shadow outputs only. All token decisions and link consumers use the original kernels.

template<int HB>
__device__ __forceinline__ void study_gu(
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
#define GU_STUDY(HB) OP study_gu_##HB(const char* b,const Matrix* m,const int* ue,const int* um,const int* us,const __half* hx,float* dst){study_gu<HB>(b,m,ue,um,us,hx,dst);}
GU_STUDY(5)
GU_STUDY(6)


template<int R,int HB>
__device__ __forceinline__ void study_shared(
    const char* b,const Matrix* m,const __half* hx,float* tmp,const Pair* p){
  (void)p;
  int is_gu=(gridDim.z==2);
  int branch=is_gu?blockIdx.z:2;
  Matrix d=m[3*384+branch];
  int s=is_gu?16:4, part=int(blockIdx.y)-R*(is_gu?24:6);
  int k_full=is_gu?H:1152;
  int n=is_gu?1152:H;
  int k=k_full/s, ks=k*part;
  const auto w=reinterpret_cast<const unsigned*>(b+d.tr)+(long long)ks*n*HB/64;
  int hx_os=is_gu?14:7;
  int hx_s=is_gu?(12+branch):6;
  const __half* x=hx+(long long)hx_s*k_full+ks;
  B* out=reinterpret_cast<B*>(tmp+(long long)(blockIdx.z*s+part)*n);
  int row_step=gridDim.z*s*n;
  dot_mma<HB,R,true>(w,x,nullptr,out,k,n,hx_os*s,0,row_step,n);
}
#define JOINT(HB,R) \
OP study_joint_gu_##HB##_##R(const char* b,const Matrix* m,const int* ue,const int* um,const int* us,const __half* hx,float* routed,float* sh,const Pair* p){ \
  if(blockIdx.y<R*24)mat_moe_gu_split_impl<HB>(b,m,ue,um,us,hx,routed); \
  else study_shared<R,10>(b,m,hx,sh,p); \
} \
OP study_joint_dn_##HB##_##R(const char* b,const Matrix* m,const int* ue,const int* um,const int* us,const __half* hx,B* routed,float* sh,const Pair* p){ \
  if(blockIdx.y<R*6)mat_moe_hb_impl<HB>(b,m,ue,um,us,hx,routed,p); \
  else study_shared<R,10>(b,m,hx,sh,p); \
}
#define JOINT_ROWS(HB) JOINT(HB,1) JOINT(HB,2) JOINT(HB,3) JOINT(HB,4) JOINT(HB,5) JOINT(HB,6)
JOINT_ROWS(5)
JOINT_ROWS(6)

OP mat_s21_combine_pack(const char* b,const Matrix* m,const float* sh_tmp,const B* partial,const float* weights,float* y,const Pair* p){
  int r=blockIdx.y, c=blockIdx.x*128+threadIdx.x;
  const float* src=sh_tmp+(long long)(r*4)*H+c;
  float sum=src[0]+src[H]+src[2*H]+src[3*H];
  Matrix d=m[3*384+2];
  __shared__ float scratch[128];
  float v=wht(sum,scratch);
  float sh=float(B((v*(1.f/128.f))*float(reinterpret_cast<const __half*>(b+d.sv)[c])));
  partial+=(long long)r*7*H;
  weights+=(long long)r*6;
  #pragma unroll
  for(int j=0;j<6;j++)if(weights[j]!=0.f)sh+=weights[j]*float(partial[j*H+c]);
  y[(long long)r*H+c]=sh;
  reinterpret_cast<float*>(p->tx)[(long long)r*H+c]=sh;
}

// Repack the rank's half of Q-B once per probe. The timed GEMM reads adjacent K tiles.
template<int HB>
__device__ void s21_tile(const char* b,const Matrix* m,unsigned* dst,const Pair* p){
  constexpr int words=HB*4;
  const unsigned* src=(const unsigned*)(b+m[0].tr);
  int tile=blockIdx.x, rank=int(p->rank);
  for(int j=threadIdx.x;j<80*words*2;j+=blockDim.x){
    int k=j/(2*words);
    dst[tile*80*2*words+j]=src[(k*2048+rank*1024+tile*2)*words+j%(2*words)];
  }
}
template<int HB,int R,bool Partial=false,int Depth=2>
__device__ __forceinline__ void s21_dot(
    const unsigned* __restrict__ tr,const __half* __restrict__ hx,
    const __half* sv,B* y,int k,int n,int stride,int offset=0,int full=0,int width=H){
  constexpr int words=HB*4;
  const int warp=threadIdx.x>>5, wtid=threadIdx.x&31;
  const int gid=wtid>>2, tig=wtid&3;
  __shared__ float out_s[R][128];
  __shared__ __align__(16) unsigned stage[4][3][2*words];
  float d[2][4]={};
  const int base_tile=blockIdx.x*8+offset/16+warp*2;
  const int nt=n/16, kt=k>>4;
  const __half* hxr=(gid<R)?(hx+(long long)gid*stride*k):nullptr;
  const unsigned* first=tr+((base_tile-offset/16)*kt)*words;
  const long long k_stride=2*words;
  auto load=[&](int slot,int t){
    if(wtid<words/2 && base_tile<nt && t<kt){
      unsigned sm=__cvta_generic_to_shared(stage[warp][slot]+4*wtid);
      const unsigned* gm=first+k_stride*t+4*wtid;
      asm volatile("cp.async.cg.shared.global [%0],[%1],16;"::"r"(sm),"l"(gm):"memory");
    }
    asm volatile("cp.async.commit_group;":::"memory");
  };
  load(0,0);
  load(1,1);
  #pragma unroll 1
  for(int t=0;t<kt;t++){
    int slot=t%3;
    load((t+2)%3,t+2);
    asm volatile("cp.async.wait_group 2;":::"memory");
    __syncwarp();
    const unsigned* st=stage[warp][slot];
    Packet<HB> left(st,wtid),right(st+words,wtid);
    __syncwarp();
    int i=t<<4;
    unsigned b0=0u, b1=0u;
    if(hxr){
      b0=__ldg(reinterpret_cast<const unsigned*>(hxr+i+2*tig));
      b1=__ldg(reinterpret_cast<const unsigned*>(hxr+i+2*tig+8));
    }
    #pragma unroll
    for(int ti=0;ti<2;ti++){
      if(base_tile+ti>=nt)continue;
      unsigned frag[4];
      (ti?right:left).fragments(frag);
      asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[ti][0]), "+f"(d[ti][1]), "+f"(d[ti][2]), "+f"(d[ti][3])
        : "r"(frag[0]), "r"(frag[2]), "r"(frag[1]), "r"(frag[3]), "r"(b0), "r"(b1));
    }
  }
  asm volatile("cp.async.wait_group 0;":::"memory");
  int r0=2*tig, r1=r0+1;
  #pragma unroll
  for(int ti=0;ti<2;ti++){
    int c0=(warp*2+ti)*16+gid;
    if(r0<R){out_s[r0][c0]=d[ti][0];out_s[r0][c0+8]=d[ti][2];}
    if(r1<R){out_s[r1][c0]=d[ti][1];out_s[r1][c0+8]=d[ti][3];}
  }
  __syncthreads();
  if constexpr(Partial){
    int c=blockIdx.x*128+threadIdx.x;
    #pragma unroll
    for(int r=0;r<R;r++){
      if(c<width)reinterpret_cast<float*>(y)[(long long)r*(full?full:width)+c]=out_s[r][threadIdx.x];
    }
  }else{
    int base=blockIdx.x*128;
    if(base+offset<n){
      for(int r=warp;r<R;r+=4){
        store_wht128(out_s[r],sv+base,y+(long long)r*stride*(full?full:n)+base);
      }
    }
  }
}

#define TILE(HB) \
OP mat_s21_tile_##HB(const char* b,const Matrix* m,unsigned* dst,const Pair* p){s21_tile<HB>(b,m,dst,p);} \
OP mat_s21_qb_##HB(const char* b,const Matrix* m,const __half* hx,B* y,const Pair* p,const unsigned* w){ \
  int s=int(p->rank)*16384; const __half* sv=(const __half*)(b+m[0].sv)+s; \
  s21_dot<HB,6,false,4>(w,hx,sv,y+s,1280,32768,1,s,32768); \
}
TILE(5) TILE(6) TILE(8) TILE(10) TILE(12)
OP transform_s21_twin(const char* b,const Matrix* a,const Matrix* kv,const B* x,__half* y){
  __shared__ float tmp[128];
  int i=blockIdx.x*128+threadIdx.x,r=blockIdx.y;
  float v=float(x[r*H+i]);
  float w=wht(v*float(((const __half*)(b+a[0].su))[i]),tmp);
  y[r*H+i]=__float2half_rn(w);
  __syncthreads();
  y[(r+6)*H+i]=__float2half_rn(wht(v*float(((const __half*)(b+kv[0].su))[i]),tmp));
}
OP mat_s21_oa(const char* b,const Matrix* a,const Matrix* next,const float* tmp,__half* dst,const Pair* p){
  int z=blockIdx.z,c=blockIdx.x*128+threadIdx.x;
  if(z/4!=int(p->rank))return;
  int slot=blockIdx.y*8+z;
  tmp+=slot*16*1024+c;
  float sum=tmp[0];
  for(int j=1;j<16;j++)sum+=tmp[j*1024];
  __shared__ float scratch[128];
  float v=wht(sum,scratch);
  B q=B(v*(1.f/128.f)*float(((const __half*)(b+a[z].sv))[c]));
  __syncthreads();
  dst[slot*1024+c]=__float2half_rn(wht(float(q)*float(((const __half*)(b+next[0].su))[z*1024+c]),scratch));
}
// Oracle: the five predecessor IDs are available only after the real sequential chain.
OP s21_markov_oracle(
    const int* mtp_ids,const B* w1,const __half* w2,B* head_out){
  __shared__ float emb[256];
  int tok=mtp_ids[blockIdx.y];
  if(threadIdx.x<256){
    emb[threadIdx.x]=(tok>=0&&tok<129280)?float(__ldg(w1+(long long)tok*256+threadIdx.x)):0.f;
  }
  __syncthreads();
  int word=blockIdx.x*256+threadIdx.x;
  if(word>=64640)return;
  const uint4* wv=reinterpret_cast<const uint4*>(w2)+(word/32)*1024+(word%32);
  float sum=0.f;
  #pragma unroll 4
  for(int i=0;i<32;i++){
    uint4 wb=__ldg(wv+32*i);
    const __half* wp=reinterpret_cast<const __half*>(&wb);
    int base=i*8;
    #pragma unroll
    for(int q=0;q<8;q++)sum=fmaf(emb[base+q],float(wp[q]),sum);
  }
  B* dst=head_out+(long long)blockIdx.y*64640+word;
  *dst=B(float(*dst)+sum);
}


OP mix_bf16_dec_split8(const B* __restrict__ x,const uint2* __restrict__ packed,float* p_tmp,const int* tok){
  const int lane=threadIdx.x&31, gid=lane>>2, tig=lane&3;
  const int grp=blockIdx.x, part=blockIdx.y;
  const int total_rows=tok[3];
  const int k_start=part*160, k_end=k_start+160;
  float d0=0.f,d1=0.f,d2=0.f,d3=0.f,sq=0.f;
  const B* xr=(gid<total_rows)?(x+(long long)gid*(4*H)):nullptr;
  const uint2* qp=packed+grp*(4*H/16)*32+lane;
  #pragma unroll 4
  for(int kt=k_start;kt<k_end;kt++){
    uint2 lo=__ldg(qp+kt*32);
    unsigned b0=0u,b1=0u;
    if(xr){
      int i=kt*16;
      b0=__ldg(reinterpret_cast<const unsigned*>(xr+i+2*tig));
      b1=__ldg(reinterpret_cast<const unsigned*>(xr+i+2*tig+8));
      if(grp==0){
        const B* p0=reinterpret_cast<const B*>(&b0);
        const B* p1=reinterpret_cast<const B*>(&b1);
        float x0=float(p0[0]),x1=float(p0[1]),x2=float(p1[0]),x3=float(p1[1]);
        sq+=x0*x0+x1*x1+x2*x2+x3*x3;
      }
    }
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
      :"+f"(d0),"+f"(d1),"+f"(d2),"+f"(d3):"r"(lo.x),"r"(0u),"r"(lo.y),"r"(0u),"r"(b0),"r"(b1));
  }
  float* dst=p_tmp+part*(6*25);
  int ra=2*tig, rb=ra+1;
  if(ra<total_rows)dst[ra*25+grp*8+gid]=d0;
  if(rb<total_rows)dst[rb*25+grp*8+gid]=d1;
  if(grp==0){
    sq+=__shfl_xor_sync(0xffffffff,sq,1);
    sq+=__shfl_xor_sync(0xffffffff,sq,2);
    if(tig==0 && gid<total_rows)dst[gid*25+24]=sq;
  }
}
OP mix_split8(const float* base,const float* scale,const float* p_tmp,float* p){
  int r=blockIdx.y;
  p+=r*25;
  int lane=threadIdx.x;
  if(lane<25){
    float s=0.f;
    #pragma unroll
    for(int k=0;k<8;k++)s+=p_tmp[(k*6+r)*25+lane];
    p[lane]=s;
  }
  __syncwarp();
  float inv=rsqrtf(p[24]/(4*H)+1.e-20f);
  if(lane<24){
    int j=lane;
    float z=p[j]*inv*scale[j<4?0:j<8?1:2]+base[j];
    p[j]=j<4?sig(z)+1.e-6f:j<8?2*sig(z):z;
  }
  __syncwarp();
  if(lane>=16)return;
  int row=lane&12, col=lane&3;
  float v=p[8+lane],peak=-INFINITY;
  #pragma unroll
  for(int j=0;j<4;j++)peak=fmaxf(peak,__shfl_sync(65535,v,row+j));
  v=expf(v-peak);
  float sum=0.f;
  #pragma unroll
  for(int j=0;j<4;j++)sum+=__shfl_sync(65535,v,row+j);
  v=v/sum+1.e-6f;
  #pragma unroll 2
  for(int k=0;k<39;k++){
    float den=1.e-6f;
    #pragma unroll
    for(int j=0;j<4;j++)den+=__shfl_sync(65535,v,(k&1)?row+j:col+4*j);
    v/=den;
  }
  p[8+lane]=v;
}

// Measure the scheduling envelope of a single publisher with independent coefficient reduction.
OP s21_overlap(const Pair* link,const float* base,const float* scale,const float* p_tmp,float* p){
  if(!blockIdx.y){exchange_pair(link,6*(H/4));return;}
  int r=blockIdx.y-1;
  p+=r*25;
  int lane=threadIdx.x;
  if(lane<25){
    float s=0.f;
    #pragma unroll
    for(int k=0;k<16;k++)s+=p_tmp[(k*6+r)*25+lane];
    p[lane]=s;
  }
  __syncwarp();
  float inv=rsqrtf(p[24]/(4*H)+1.e-20f);
  if(lane<24){
    int j=lane;
    float z=p[j]*inv*scale[j<4?0:j<8?1:2]+base[j];
    p[j]=j<4?sig(z)+1.e-6f:j<8?2*sig(z):z;
  }
  __syncwarp();
  if(lane>=16)return;
  int row=lane&12, col=lane&3;
  float v=p[8+lane],peak=-INFINITY;
  #pragma unroll
  for(int j=0;j<4;j++)peak=fmaxf(peak,__shfl_sync(65535,v,row+j));
  v=expf(v-peak);
  float sum=0.f;
  #pragma unroll
  for(int j=0;j<4;j++)sum+=__shfl_sync(65535,v,row+j);
  v=v/sum+1.e-6f;
  #pragma unroll 2
  for(int k=0;k<39;k++){
    float den=1.e-6f;
    #pragma unroll
    for(int j=0;j<4;j++)den+=__shfl_sync(65535,v,(k&1)?row+j:col+4*j);
    v/=den;
  }
  p[8+lane]=v;
}

OP s21_scatter(const B* src,const float* p,const float* y,B* dst){
  int i=blockIdx.x*256+threadIdx.x;
  src+=blockIdx.y*4*H;dst+=blockIdx.y*4*H;p+=blockIdx.y*25;
  float yi=y[blockIdx.y*H+i];
  float a[4];
  #pragma unroll
  for(int j=0;j<4;j++)a[j]=float(src[j*H+i]);
  #pragma unroll
  for(int j=0;j<4;j++){
    float t=p[4+j]*yi;
    #pragma unroll
    for(int k=0;k<4;k++) t+=p[8+4*k+j]*a[k];
    dst[j*H+i]=B(t);
  }
}
OP s21_add_scatter(const B* src,const float* p,const float* y,B* dst,const uint4* const* rx){
  int i=blockIdx.x*256+threadIdx.x;
  src+=blockIdx.y*4*H;dst+=blockIdx.y*4*H;p+=blockIdx.y*25;
  float yi=y[blockIdx.y*H+i]+((const float*)(*rx))[blockIdx.y*H+i];
  float a[4];
  #pragma unroll
  for(int j=0;j<4;j++)a[j]=float(src[j*H+i]);
  #pragma unroll
  for(int j=0;j<4;j++){
    float t=p[4+j]*yi;
    #pragma unroll
    for(int k=0;k<4;k++) t+=p[8+4*k+j]*a[k];
    dst[j*H+i]=B(t);
  }
}
OP mat_s21_add(const uint4* const* received,const float* x,float* y){
  int row=blockIdx.y, col=blockIdx.x*128+threadIdx.x;
  const float4* peer=reinterpret_cast<const float4*>(*received)+(long long)row*(H/4);
  const float4* dst=reinterpret_cast<const float4*>(x+(long long)row*H);
  float4 a=dst[col], b=peer[col];
  reinterpret_cast<float4*>(y)[(long long)row*(H/4)+col]=make_float4(a.x+b.x,a.y+b.y,a.z+b.z,a.w+b.w);
}

// Alternative head pipeline, one extra in-flight K stripe per warp.
template<int HB,int R,bool Partial=false,int Depth=2>
__device__ __forceinline__ void s21_d3(
    const unsigned* __restrict__ tr,const __half* __restrict__ hx,
    const __half* sv,B* y,int k,int n,int stride,int offset=0,int full=0,int width=H){
  constexpr int words=HB*4;
  const int warp=threadIdx.x>>5, wtid=threadIdx.x&31;
  const int gid=wtid>>2, tig=wtid&3;
  __shared__ float out_s[R][128];
  __shared__ __align__(16) unsigned stage[4][4][2*words];
  float d[2][4]={};
  const int base_tile=blockIdx.x*8+offset/16+warp*2;
  const int nt=n/16, kt=k>>4;
  const __half* hxr=(gid<R)?(hx+(long long)gid*stride*k):nullptr;
  const unsigned* first=tr+base_tile*words;
  const long long k_stride=(long long)nt*words;
  auto load=[&](int slot,int t){
    if(wtid<words/2 && base_tile<nt && t<kt){
      unsigned sm=__cvta_generic_to_shared(stage[warp][slot]+4*wtid);
      const unsigned* gm=first+k_stride*t+4*wtid;
      asm volatile("cp.async.cg.shared.global [%0],[%1],16;"::"r"(sm),"l"(gm):"memory");
    }
    asm volatile("cp.async.commit_group;":::"memory");
  };
  load(0,0);
  load(1,1);load(2,2);
  #pragma unroll 1
  for(int t=0;t<kt;t++){
    int slot=t%4;
    load((t+3)%4,t+3);
    asm volatile("cp.async.wait_group 3;":::"memory");
    __syncwarp();
    const unsigned* st=stage[warp][slot];
    Packet<HB> left(st,wtid),right(st+words,wtid);
    __syncwarp();
    int i=t<<4;
    unsigned b0=0u, b1=0u;
    if(hxr){
      b0=__ldg(reinterpret_cast<const unsigned*>(hxr+i+2*tig));
      b1=__ldg(reinterpret_cast<const unsigned*>(hxr+i+2*tig+8));
    }
    #pragma unroll
    for(int ti=0;ti<2;ti++){
      if(base_tile+ti>=nt)continue;
      unsigned frag[4];
      (ti?right:left).fragments(frag);
      asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[ti][0]), "+f"(d[ti][1]), "+f"(d[ti][2]), "+f"(d[ti][3])
        : "r"(frag[0]), "r"(frag[2]), "r"(frag[1]), "r"(frag[3]), "r"(b0), "r"(b1));
    }
  }
  asm volatile("cp.async.wait_group 0;":::"memory");
  int r0=2*tig, r1=r0+1;
  #pragma unroll
  for(int ti=0;ti<2;ti++){
    int c0=(warp*2+ti)*16+gid;
    if(r0<R){out_s[r0][c0]=d[ti][0];out_s[r0][c0+8]=d[ti][2];}
    if(r1<R){out_s[r1][c0]=d[ti][1];out_s[r1][c0+8]=d[ti][3];}
  }
  __syncthreads();
  if constexpr(Partial){
    int c=blockIdx.x*128+threadIdx.x;
    #pragma unroll
    for(int r=0;r<R;r++){
      if(c<width)reinterpret_cast<float*>(y)[(long long)r*(full?full:width)+c]=out_s[r][threadIdx.x];
    }
  }else{
    int base=blockIdx.x*128;
    if(base+offset<n){
      for(int r=warp;r<R;r+=4){
        store_wht128(out_s[r],sv+base,y+(long long)r*stride*(full?full:n)+base);
      }
    }
  }
}

#define H3(R) \
OP mat_s21_head_##R(const char* b,const Matrix* m,const __half* hx,B* y,const Pair* p){ \
 const __half* sv=(const __half*)(b+m[0].sv)+int(p->rank)*64640; \
 s21_d3<12,R,false,4>((const unsigned*)(b+m[0].tr),hx,sv,y,H,64640,1,0,64640); \
}
H3(5) H3(6)
