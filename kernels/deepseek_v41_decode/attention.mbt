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
    $|  float reg[5], ss=0.f;
    $|  #pragma unroll
    $|  for(int k=0;k<5;k++){
    $|    float v=float(__ldg(a+k*256+threadIdx.x));
    $|    reg[k]=v; ss+=v*v;
    $|  }
    $|  float inv=rsqrtf(sum256(ss)/1280+1.e-20f);
    $|  #pragma unroll
    $|  for(int k=0;k<5;k++){
    $|    int i=k*256+threadIdx.x;
    $|    a[i]=B(reg[k]*inv*float(__ldg(w+i)));
    $|  }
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
    $|  float v0=float(__ldg(a+threadIdx.x)), v1=float(__ldg(a+threadIdx.x+256));
    $|  float inv=rsqrtf(sum256(v0*v0+v1*v1)/512+1.e-20f);
    $|  B d0=B(v0*inv*float(__ldg(w+threadIdx.x)));
    $|  B d1=B(v1*inv*float(__ldg(w+threadIdx.x+256)));
    $|  dest[threadIdx.x]=d0; dest[threadIdx.x+256]=d1;
    $|  if(pooled){a[threadIdx.x]=d0; a[threadIdx.x+256]=d1;}
    $|  __syncthreads();
    $|  if(threadIdx.x<32)rotate_pair(dest,threadIdx.x,pooled?row*ratio:pos,ratio>0);
    $|}
    $|// Side-stream overlapped window save_kv (runs on b->compute concurrently with q_norm + wq_b).
    $|OP lf_overlap_save_kv(const int* t,const B* a,const B* w,B* cache){
    $|  t+=blockIdx.y*4;a+=blockIdx.y*512;
    $|  int pos=t[1],ratio=t[2];
    $|  int row=pos&1023;
    $|  B* dest=cache+row*512;
    $|  float v0=float(__ldg(a+threadIdx.x)), v1=float(__ldg(a+threadIdx.x+256));
    $|  float inv=rsqrtf(sum256(v0*v0+v1*v1)/512+1.e-20f);
    $|  dest[threadIdx.x]=B(v0*inv*float(__ldg(w+threadIdx.x)));
    $|  dest[threadIdx.x+256]=B(v1*inv*float(__ldg(w+threadIdx.x+256)));
    $|  __syncthreads();
    $|  if(threadIdx.x<32)rotate_pair(dest,threadIdx.x,pos,ratio>0);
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
    $|// Bit-exact 4-head-per-CTA decode attention (grid_x=8, grid_y=rows, 4x fewer KV reads,
    $|// zero idle rank CTAs, identical serial FP32 V accumulation order as attend).
    $|OP attend_decode_quad(const int* t,B* q,const B* window,const B* pooled,const float* sink,const int* sel,B* out){
    $|  t+=blockIdx.y*4;sel+=blockIdx.y*512;
    $|  const int h0=4*blockIdx.x+32*((t[0]>>20)-1),pos=t[1],ratio=t[2];
    $|  const int tid=threadIdx.x,lane=tid&31;
    $|  const int nw=min(pos+1,128),nc=ratio?(pos+1)/ratio:0,n=nw+min(nc,512);
    $|  __shared__ int offsets[640];
    $|  __shared__ float weights[4][644],partial[4][8],den[4];
    $|  __shared__ float query[4][512];
    $|  B* x=q+(long long)blockIdx.y*32768+h0*512;
    $|  FOR(j,n)offsets[j]=512*(j<nw?((j+128*((pos-j)/128))&1023):(nc>512?sel[j-nw]:j-nw));
    $|  if(tid<128)rotate_pair(x+512*(tid>>5),lane,pos,ratio>0);
    $|  __syncthreads();
    $|  #pragma unroll
    $|  for(int a=0;a<4;a++){
    $|    FOR(i,512)query[a][i]=float(x[a*512+i]);
    $|  }
    $|  __syncthreads();
    $|  for(int j=tid>>5;j<n;j+=8){
    $|    const uint4* key4=reinterpret_cast<const uint4*>((j<nw?window:pooled)+offsets[j]);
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
    $|    #pragma unroll 16
    $|    for(int j=0;j<n;j++)sum+=weights[tid][j];
    $|    den[tid]=sum;
    $|  }
    $|  __syncthreads();
    $|  FOR(j,n){
    $|    weights[0][j]/=den[0]; weights[1][j]/=den[1];
    $|    weights[2][j]/=den[2]; weights[3][j]/=den[3];
    $|  }
    $|  __syncthreads();
    $|  B* y=out+(long long)blockIdx.y*32768+h0*512;
    $|  float z00=0.f,z01=0.f,z02=0.f,z03=0.f;
    $|  float z10=0.f,z11=0.f,z12=0.f,z13=0.f;
    $|  #pragma unroll 16
    $|  for(int j=0;j<n;j++){
    $|    const B* kv=(j<nw?window:pooled)+offsets[j];
    $|    unsigned qv=__ldg(reinterpret_cast<const unsigned*>(kv)+tid);
    $|    float k0=__uint_as_float(qv<<16),k1=__uint_as_float(qv&0xffff0000u);
    $|    float w0=weights[0][j],w1=weights[1][j],w2=weights[2][j],w3=weights[3][j];
    $|    z00=fmaf(w0,k0,z00); z10=fmaf(w0,k1,z10);
    $|    z01=fmaf(w1,k0,z01); z11=fmaf(w1,k1,z11);
    $|    z02=fmaf(w2,k0,z02); z12=fmaf(w2,k1,z12);
    $|    z03=fmaf(w3,k0,z03); z13=fmaf(w3,k1,z13);
    $|  }
    $|  y[0*512+tid*2]=B(z00); y[0*512+tid*2+1]=B(z10);
    $|  y[1*512+tid*2]=B(z01); y[1*512+tid*2+1]=B(z11);
    $|  y[2*512+tid*2]=B(z02); y[2*512+tid*2+1]=B(z12);
    $|  y[3*512+tid*2]=B(z03); y[3*512+tid*2+1]=B(z13);
    $|  __syncthreads();
    $|  if(tid<128)rotate_pair(y+512*(tid>>5),lane,-pos,ratio>0);
    $|}
  code
}
