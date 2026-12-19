///|
fn attention() -> String {
  let code =
    $|// Token metadata: id, position, compression ratio, live rows.
    $|// Adjacent complex pairs occupy the final 64 coordinates.
    $|__device__ void rotate_pair(B* a, int j, int position, bool compressed){
    $|  float r=powf(compressed?160000.f:10000.f,-float(j)/32.f);
    $|  if(compressed)r*=1.f-(15.f/16.f)*fminf(1.f,fmaxf(0.f,(j-15.f)/10.f));
    $|  float s,c;sincosf(position*r,&s,&c);
    $|  int i=448+2*j;
    $|  float x=float(a[i]),y=float(a[i+1]);
    $|  a[i]=B(c*x-s*y);a[i+1]=B(c*y+s*x);
    $|}
    $|OP q_norm(B* a,const B* w){
    $|  float ss=0;FOR(i,1280){float v=float(a[i]);ss+=v*v;}
    $|  float inv=rsqrtf(sum256(ss)/1280+1.e-20f);
    $|  FOR(i,1280)a[i]=B(float(a[i])*inv*float(w[i]));
    $|}
    $|OP pool2(const int* t,const B* kv,const B* gate,const float* ape,float* prev,B* out){
    $|  int i=threadIdx.x+blockIdx.x*256;
    $|  float v=float(kv[i]),z=float(gate[i])+ape[(t[1]&1)*512+i];
    $|  if(!(t[1]&1)){prev[i]=v;prev[512+i]=z;}
    $|  else{float g=sig(z-prev[i+512]);out[i]=B(prev[i]*(1.f-g)+v*g);}
    $|}
    $|OP save_kv(const int* t,const B* a,const B* w,B* cache){
    $|  int pos=t[1],ratio=t[2];bool pooled=gridDim.x==2;
    $|  if(blockIdx.x || (pooled && ratio==2 && !(pos&1)))return;
    $|  int row=pooled?pos/ratio:pos%128;
    $|  B* dest=cache+row*512;
    $|  float ss=0;FOR(i,512){float v=float(a[i]);ss+=v*v;}
    $|  float inv=rsqrtf(sum256(ss)/512+1.e-20f);
    $|  FOR(i,512)dest[i]=B(float(a[i])*inv*float(w[i]));
    $|  __syncthreads();
    $|  if(threadIdx.x<32)rotate_pair(dest,threadIdx.x,pooled?row*ratio:pos,ratio>0);
    $|}
    $|OP attend(const int* t,B* q,const B* window,const B* pooled,const float* sink,B* out){
    $|  const int pos=t[1],ratio=t[2],h=blockIdx.x,tid=threadIdx.x;
    $|  const int nw=min(pos+1,128),n=nw+(ratio?(pos+1)/ratio:0);
    $|  __shared__ float weights[640];
    $|  __shared__ float query[512];
    $|  B* x=q+512*h;
    $|  if(tid<32)rotate_pair(x,tid,pos,ratio>0);
    $|  __syncthreads();
    $|  FOR(i,512)query[i]=float(x[i]);
    $|  __syncthreads();
    $|  int lane=tid%32;
    $|  for(int j=tid/32;j<n;j+=8){
    $|    const B* key=j<nw?window+j*512:pooled+(j-nw)*512;
    $|    float d=0;
    $|    for(int i=lane;i<512;i+=32)d+=query[i]*float(key[i]);
    $|    for(int s=16;s;s>>=1)d+=__shfl_xor_sync(0xffffffff,d,s);
    $|    if(!lane)weights[j]=d*0.044194173824f;
    $|  }
    $|  __syncthreads();
    $|  if(!tid){
    $|    float m=sink[h]; for(int j=0;j<n;j++)m=fmaxf(m,weights[j]);
    $|    float den=expf(sink[h]-m);
    $|    for(int j=0;j<n;j++){weights[j]=expf(weights[j]-m);den+=weights[j];}
    $|    for(int j=0;j<n;j++)weights[j]/=den;
    $|  }
    $|  __syncthreads();
    $|  B* y=out+512*h;
    $|  FOR(i,512){
    $|    float z=0;
    $|    for(int j=0;j<n;j++)z+=weights[j]*float(j<nw?window[j*512+i]:pooled[(j-nw)*512+i]);
    $|    y[i]=B(z);
    $|  }
    $|  __syncthreads();
    $|  if(tid<32)rotate_pair(y,tid,-pos,ratio>0);
    $|}
  code
}
