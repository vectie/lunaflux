///|
fn attention() -> String {
  let code =
    $|// Token metadata: id, position, compression ratio, live rows.
    $|// Adjacent complex pairs occupy the final 64 coordinates.
    $|__device__ void rotate_pair(B* a, int j, int position, bool compressed,int start=448){
    $|  float r=powf(compressed?160000.f:10000.f,-float(j)/32.f);
    $|  if(compressed)r*=1.f-(15.f/16.f)*fminf(1.f,fmaxf(0.f,(j-15.f)/10.f));
    $|  float s,c;sincosf(position*r,&s,&c);
    $|  int i=start+2*j;
    $|  float x=float(a[i]),y=float(a[i+1]);
    $|  a[i]=B(c*x-s*y);a[i+1]=B(c*y+s*x);
    $|}
    $|OP q_norm(B* a,const B* w){
    $|  a+=blockIdx.y*1280;
    $|  float ss=0;FOR(i,1280){float v=float(a[i]);ss+=v*v;}
    $|  float inv=rsqrtf(sum256(ss)/1280+1.e-20f);
    $|  FOR(i,1280)a[i]=B(float(a[i])*inv*float(w[i]));
    $|}
    $|// Stage the previous 128 rows before overwriting the ring. Absolute
    $|// positions and modulo-128 key traversal stay in the original order.
    $|OP window_begin(const int* t,const B* ring,B* linear){
    $|  int j=blockIdx.y;
    $|  if(t[1])FOR(i,512)linear[j*512+i]=ring[((t[1]-128+j)&1023)*512+i];
    $|}
    $|OP window_end(const int* t,const B* linear,B* ring){
    $|  int j=t[3]-1024+blockIdx.y;
    $|  if(j<0)return;
    $|  FOR(i,512)ring[((t[1]+j)&1023)*512+i]=linear[(j+128)*512+i];
    $|}
    $|OP window_clear_tail(const int* t,B* ring){
    $|  int j=(t[1]+t[3]-128+blockIdx.y)&1023;
    $|  FOR(i,512)ring[j*512+i]=B(0.f);
    $|}
    $|OP pool2(const int* t,const B* kv,const B* gate,const float* ape,float* prev,B* out){
    $|  t+=blockIdx.y*4;kv+=blockIdx.y*512;gate+=blockIdx.y*512;out+=blockIdx.y*512;
    $|  int i=threadIdx.x+blockIdx.x*256;
    $|  float v=float(kv[i]),z=float(gate[i])+ape[(t[1]&1)*512+i];
    $|  // 512 prompt rows span 256 distinct pairs. Do not alias concurrent even-row CTAs.
    $|  prev+=((t[1]>>1)&255)*1024;
    $|  if(!(t[1]&1)){if(blockIdx.y+512>=gridDim.y){prev[i]=v;prev[512+i]=z;}return;}
    $|  // First odd row may follow a rejected draft. Never read a later pair.
    $|  float a=blockIdx.y?float(kv[i-512]):prev[i];
    $|  float b=blockIdx.y?float(gate[i-512])+ape[i]:prev[512+i];
    $|  float g=sig(z-b);out[i]=B(a*(1.f-g)+v*g);
    $|}
    $|OP save_kv(const int* t,B* a,const B* w,B* cache){
    $|  t+=blockIdx.y*4;a+=blockIdx.y*512;
    $|  int pos=t[1],ratio=t[2];bool pooled=gridDim.x==2;
    $|  if(blockIdx.x || (pooled && ratio==2 && !(pos&1)))return;
    $|  int row=pooled?pos/ratio:gridDim.x==3?128+int(blockIdx.y):(pos&1023);
    $|  B* dest=cache+row*512;
    $|  float ss=0;FOR(i,512){float v=float(a[i]);ss+=v*v;}
    $|  float inv=rsqrtf(sum256(ss)/512+1.e-20f);
    $|  FOR(i,512){dest[i]=B(float(a[i])*inv*float(w[i]));if(pooled)a[i]=dest[i];}
    $|  __syncthreads();
    $|  if(threadIdx.x<32)rotate_pair(dest,threadIdx.x,pooled?row*ratio:pos,ratio>0);
    $|}
    $|// The strip planner guarantees >=254 rows. Read the extent from
    $|// immutable ratio-0 metadata, never from the in-place destination.
    $|OP replay_compact(const int* header,int4* t,uint4* x,float* mix){
    $|  int r=blockIdx.y,src=header[3]-int(gridDim.y)+r;
    $|  FOR(j,4*H/8)x[r*(4*H/8)+j]=x[src*(4*H/8)+j];
    $|  if(threadIdx.x<25)mix[r*25+threadIdx.x]=mix[src*25+threadIdx.x];
    $|  if(!threadIdx.x){int4 v=t[src];v.w=gridDim.y;t[r]=v;}
    $|}
    $|template<bool Replay>
    $|__device__ __forceinline__ void attend_local(const int* t,B* q,const B* window,const B* pooled,const float* sink,const int* sel,B* out){
    $|  t+=blockIdx.y*4;q+=blockIdx.y*32768;out+=blockIdx.y*32768;sel+=blockIdx.y*512;
    $|  const int pos=t[1],ratio=t[2],h=blockIdx.x,tid=threadIdx.x;
    $|  if((t[0]>>20) && h/32!=(t[0]>>20)-1)return;
    $|  const int nw=Replay?int(blockIdx.y)+1:min(pos+1,128),nc=ratio?(pos+1)/ratio:0,n=nw+min(nc,512);
    $|  __shared__ int offsets[640];
    $|  FOR(j,n)offsets[j]=512*(j<nw?((Replay?pos-int(blockIdx.y)+j:j+128*((pos-j)/128))&1023):nc>512?sel[j-nw]:j-nw);
    $|  __shared__ float weights[640];
    $|  __shared__ float query[512];
    $|  B* x=q+512*h;
    $|  if(tid<32)rotate_pair(x,tid,pos,ratio>0);
    $|  __syncthreads();
    $|  FOR(i,512)query[i]=float(x[i]);
    $|  __syncthreads();
    $|  int lane=tid%32;
    $|  for(int j=tid/32;j<n;j+=8){
    $|    const B* key=j<nw?window+offsets[j]:pooled+offsets[j];
    $|    float d=0;
    $|    for(int i=lane;i<512;i+=32)d=fmaf(query[i],float(__ldg(key+i)),d);
    $|    for(int s=16;s;s>>=1)d+=__shfl_xor_sync(0xffffffff,d,s);
    $|    if(!lane)weights[j]=d*0.044194173824f;
    $|  }
    $|  __syncthreads();
    $|  // Parallel extrema and exponentials. Retain the checkpoint order
    $|  // of the denominator and value reductions.
    $|  __shared__ float partial[8],den;
    $|  float peak=sink[h];FOR(j,n)peak=fmaxf(peak,weights[j]);
    $|  for(int d=16;d;d>>=1)peak=fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,d));
    $|  if(!lane)partial[tid/32]=peak;
    $|  __syncthreads();
    $|  peak=partial[tid%8];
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
    $|  B* y=out+512*h;
    $|  float z0=0.f, z1=0.f;
    $|  #pragma unroll 4
    $|  for(int j=0;j<n;j++){
    $|    float w=weights[j];
    $|    const B* kv=(j<nw?window:pooled)+offsets[j];
    $|    z0=fmaf(w,float(__ldg(kv+tid)),z0);
    $|    z1=fmaf(w,float(__ldg(kv+tid+256)),z1);
    $|  }
    $|  y[tid]=B(z0);
    $|  y[tid+256]=B(z1);
    $|  __syncthreads();
    $|  if(tid<32)rotate_pair(y,tid,-pos,ratio>0);
    $|}
    $|OP attend(const int* t,B* q,const B* w,const B* p,const float* s,const int* i,B* y){
    $|  attend_local<false>(t,q,w,p,s,i,y);
    $|}
    $|OP attend_replay(const int* t,B* q,const B* w,const B* p,const float* s,const int* i,B* y){
    $|  attend_local<true>(t,q,w,p,s,i,y);
    $|}
  code
}
