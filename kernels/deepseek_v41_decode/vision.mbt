///|
fn vision() -> String {
  let code =
    $|#include <mma.h>
    $|// p = source width,height; patch columns,rows; patches; merged rows; image slots.
    $|// RGB, letterboxed to a multiple of 14. Channel-major order inside each patch.
    $|__device__ float cubic_v(float x){
    $|  x=fabsf(x);
    $|  return x<1.f?1.f+x*x*(1.5f*x-2.5f):(x<2.f?2.f+x*(-4.f+x*(2.5f-.5f*x)):0.f);
    $|}
    $|OP vit_pixels(const int* p,const unsigned char* rgb,B* patches){
    $|  int a=blockIdx.y,w=p[0],h=p[1],W=14*p[2],Y=14*p[3];
    $|  float scale=fminf(float(W)/w,float(Y)/h);
    $|  int rw=max(1,__float2int_rn(w*scale)),rh=max(1,__float2int_rn(h*scale));
    $|  FOR(i,588){
    $|    int x=a%p[2]*14+i%14-(W-rw)/2,y=a/p[2]*14+i%196/14-(Y-rh)/2;
    $|    float val=127.f;
    $|    if(x>=0&&y>=0&&x<rw&&y<rh){
    $|      float u=(x+.5f)*w/rw-.5f,v=(y+.5f)*h/rh-.5f;
    $|      int bx=__float2int_rd(u),by=__float2int_rd(v);
    $|      val=0;
    $|      for(int j=by-1;j<=by+2;j++)
    $|        for(int k=bx-1;k<=bx+2;k++)
    $|          val+=cubic_v(u-k)*cubic_v(v-j)*rgb[(min(h-1,max(0,j))*w+min(w-1,max(0,k)))*3+i/196];
    $|    }
    $|    patches[a*588+i]=B(fminf(255.f,fmaxf(0.f,roundf(val)))*(2.f/255.f)-1.f);
    $|  }
    $|}
    $|OP vit_norm(const B* x,const B* weight,B* y){
    $|  x+=blockIdx.y*1024;y+=blockIdx.y*1024;
    $|  float a=0;
    $|  FOR(i,1024)a+=float(x[i])*float(x[i]);
    $|  float r=rsqrtf(sum256(a)/1024.f+1.e-6f);
    $|  FOR(i,1024)y[i]=B(float(x[i])*r*float(weight[i]));
    $|}
    $|// One CTA per 32 x 64 output tile. Accumulate BF16 products in FP32.
    $|// K=588 in the patch projection. Zero-fill its tail, and partial height tiles.
    $|template<int K,int N,bool bias,bool add,bool merged>
    $|__device__ void vit_mm(const int* p,const B* x,const B* w,const B* b,B* y){
    $|  using namespace nvcuda;
    $|  __shared__ __align__(32) B a[32*24],bt[64*24];
    $|  __shared__ __align__(32) float tmp[32*64];
    $|  int m=p[merged?5:4],r=blockIdx.y*32,c=blockIdx.x*64,lane=threadIdx.x;
    $|  int wi=(lane/32)/4*16,wj=(lane/32)%4*16;
    $|  wmma::fragment<wmma::accumulator,16,16,16,float> acc;
    $|  wmma::fill_fragment(acc,0.f);
    $|  for(int s=0;s<K;s+=16){
    $|    for(int t=lane;t<32*16;t+=256){
    $|      int i=t/16,k=s+t%16;
    $|      a[i*24+t%16]=r+i<m&&k<K?x[(r+i)*K+k]:B(0.f);
    $|    }
    $|    for(int t=lane;t<64*16;t+=256){
    $|      int j=t/16,k=s+t%16;
    $|      bt[j*24+t%16]=k<K?w[(c+j)*K+k]:B(0.f);
    $|    }
    $|    __syncthreads();
    $|    wmma::fragment<wmma::matrix_a,16,16,16,B,wmma::row_major> fa;
    $|    wmma::fragment<wmma::matrix_b,16,16,16,B,wmma::col_major> fb;
    $|    wmma::load_matrix_sync(fa,a+wi*24,24);
    $|    wmma::load_matrix_sync(fb,bt+wj*24,24);
    $|    wmma::mma_sync(acc,fa,fb,acc);
    $|    __syncthreads();
    $|  }
    $|  wmma::store_matrix_sync(tmp+wi*64+wj,acc,64,wmma::mem_row_major);
    $|  __syncthreads();
    $|  FOR(i,2048){
    $|    int u=r+i/64,v=c+i%64;
    $|    if(u>=m)continue;
    $|    float f=tmp[i];
    $|    if(bias)f+=float(b[v]);
    $|    if(add)f=float(B(f))+float(y[u*N+v]);
    $|    y[u*N+v]=B(f);
    $|  }
    $|}
    $|#define VMM(NAME,K,N,BIAS,ADD,MERGE) OP NAME(const int*p,const B*x,const B*w,const B*b,B*y){vit_mm<K,N,BIAS,ADD,MERGE>(p,x,w,b,y);}
    $|VMM(vit_patch,588,1024,true,false,false)
    $|VMM(vit_qkv,1024,3072,true,false,false)
    $|VMM(vit_out,1024,1024,true,true,false)
    $|VMM(vit_gate,1024,5632,false,false,false)
    $|VMM(vit_down,2816,1024,false,true,false)
    $|VMM(vit_proj1,9216,5120,true,false,true)
    $|VMM(vit_proj2,5120,5120,true,false,true)
    $|#undef VMM
    $|OP vit_rope(const int* p,B* qkv){
    $|  int row=blockIdx.y;
    $|  FOR(i,1024){
    $|    int k=i%32;
    $|    float theta=float(k<16?row/p[2]:row%p[2])*powf(10000.f,-float(k%16)/16.f);
    $|    float s,c;sincosf(theta,&s,&c);
    $|    B* v=qkv+row*3072+i/32*64+k;
    $|    float a=float(v[0]),b=float(v[32]);
    $|    v[0]=B(a*c-b*s);v[32]=B(b*c+a*s);
    $|  }
    $|}
    $|// Bidirectional softmax. One score row per block, never allocate an N x N matrix.
    $|OP vit_attend(const int* p,const B* qkv,B* y){
    $|  __shared__ float logits[9216],part[256];
    $|  int r=blockIdx.y,n=p[4],head=blockIdx.x,l=threadIdx.x;
    $|  const B* base=qkv+head*64;
    $|  const B* q=base+r*3072;
    $|  int col=(l%8)*8;
    $|  float reg[8];
    $|  #pragma unroll
    $|  for(int j=0;j<8;j++)reg[j]=float(q[col+j]);
    $|  float peak=-INFINITY;
    $|  for(int k=(l/32)*4;k<n;k+=32){
    $|    int row=k+l%32/8;
    $|    const B* key=base+min(row,n-1)*3072+1024+col;
    $|    float s=0;
    $|    #pragma unroll
    $|    for(int j=0;j<8;j++)s+=reg[j]*float(key[j]);
    $|    for(int d=4;d;d/=2)s+=__shfl_xor_sync(0xffffffff,s,d,8);
    $|    if(l%8==0 && row<n)logits[row]=s*.125f;
    $|    peak=fmaxf(peak,s*.125f);
    $|  }
    $|  part[l]=peak;__syncthreads();
    $|  for(int d=128;d;d/=2){
    $|    if(l<d)part[l]=fmaxf(part[l],part[l+d]);
    $|    __syncthreads();
    $|  }
    $|  peak=part[0];__syncthreads();
    $|  float sum=0;
    $|  FOR(i,n){float v=expf(logits[i]-peak);logits[i]=v;sum+=v;}
    $|  float z=sum256(sum);
    $|  float out=0;
    $|  for(int k=l/64;k<n;k+=4)out+=logits[k]*float(base[k*3072+2048+l%64]);
    $|  part[l]=out;__syncthreads();
    $|  if(l<64)y[r*1024+head*64+l]=B((part[l]+part[l+64]+part[l+128]+part[l+192])/z);
    $|}
    $|OP vit_silu(const B* pair,B* y){
    $|  int r=blockIdx.y;
    $|  FOR(j,2816){
    $|    float x=float(pair[r*5632+j]);
    $|    y[r*2816+j]=B(float(B(x*sig(x)))*float(pair[r*5632+2816+j]));
    $|  }
    $|}
    $|OP vit_unfold(const int* p,const B* x,B* y){
    $|  int r=blockIdx.y,cols=(p[2]+2)/3;
    $|  FOR(j,9216){
    $|    int u=r/cols*3+j%9/3,v=r%cols*3+j%3;
    $|    y[r*9216+j]=u<p[3]&&v<p[2]?x[(u*p[2]+v)*1024+j/9]:B(0.f);
    $|  }
    $|}
    $|OP vit_gelu(B* h){
    $|  h+=blockIdx.y*H;
    $|  FOR(i,H){float a=float(h[i]);h[i]=B(.5f*a*(1.f+erff(.70710678118f*a)));}
    $|}
    $|OP vit_pack(const int* p,const B* x,const B* first,const B* nl,const B* last,B* y){
    $|  int r=blockIdx.y,w=(p[2]+2)/3,idx=r-1;
    $|  const B* src=r==0?first:r==p[6]-1?last:idx%(w+1)==w?nl:x+(idx-idx/(w+1))*H;
    $|  FOR(i,H)y[r*H+i]=src[i];
    $|}
  code
}
