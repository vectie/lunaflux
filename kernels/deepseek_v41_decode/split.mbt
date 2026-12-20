///|
fn split() -> String {
  let code =
    $|// Short sequences have too few column CTAs for the wide K projections.
    $|// Split only at EXL3 tile boundaries and fold partials in fixed K order.
    $|// N is the number of local output columns, not the packed row stride.
    $|struct Slice {
    $|  int n,k,s,shift;
    $|  __device__ explicit Slice(int width,int rank) {
    $|    int z=gridDim.z;
    $|    n=z==14?1152:width;
    $|    k=z==7?2304:z==8?4096:n==16384||n==4096?1280:n==H?8192:H;
    $|    s=z==8||(z==1&&n<=H)?16:4;
    $|    shift=(z==14||z==7||n==16384)?rank*n:0;
    $|  }
    $|};
    $|OP mat_split(const char* b,const Matrix* m,const int* ids,const float* hx,float* tmp,const Pair* p){
    $|  int rank=p->rank;
    $|  if(gridDim.z==8&&blockIdx.z/4!=rank)return;
    $|  Slice a(gridDim.x*256,rank);
    $|  int row=blockIdx.y/a.s, part=blockIdx.y%a.s;
    $|  int slot=row*gridDim.z+blockIdx.z;
    $|  Matrix d=matrix(m,ids,row);
    $|  int k=(a.k==8192?4096:a.k)/a.s;
    $|  int ks=k*part+(a.k==8192?rank*4096:0);
    $|  int pitch=a.n==16384?32768:a.n;
    $|  int offset=a.n==16384?a.shift:0;
    $|  const auto w=reinterpret_cast<const unsigned*>(b+d.tr)+(long long)ks*pitch*d.bits/64;
    $|  const float* x=hx+slot*a.k+ks;
    $|  B* out=reinterpret_cast<B*>(tmp+(slot*a.s+part)*a.n);
    $|  if(d.bits==5)dot_pair<5,1,true>(w,x,nullptr,out,k,pitch,1,offset,0,a.n);
    $|  else if(d.bits==6)dot_pair<6,1,true>(w,x,nullptr,out,k,pitch,1,offset,0,a.n);
    $|  else if(d.bits==10)dot_pair<10,1,true>(w,x,nullptr,out,k,pitch,1,offset,0,a.n);
    $|  else dot_pair<12,1,true>(w,x,nullptr,out,k,pitch,1,offset,0,a.n);
    $|}
    $|OP mat_merge(const char* b,const Matrix* m,const int* ids,const float* tmp,B* out,const Pair* p){
    $|  int rank=p->rank,z=gridDim.z;
    $|  if(z==8&&blockIdx.z/4!=rank)return;
    $|  Slice a(gridDim.x*128,rank);
    $|  int slot=blockIdx.y*z+blockIdx.z;
    $|  int c=blockIdx.x*128+threadIdx.x;
    $|  tmp+=slot*a.s*a.n+c;
    $|  float sum=tmp[0];
    $|  for(int j=1;j<a.s;j++)sum+=tmp[j*a.n];
    $|  if(a.k==8192){reinterpret_cast<float*>(out)[slot*H+c]=sum;return;}
    $|  Matrix d=matrix(m,ids,blockIdx.y);
    $|  int width=(z==14||z==7||a.n==16384)?2*a.n:a.n;
    $|  __shared__ float scratch[128];
    $|  float v=wht(sum,scratch);
    $|  out[slot*width+a.shift+c]=B((v*(1.f/128.f))*float(reinterpret_cast<const __half*>(b+d.sv)[a.shift+c]));
    $|}
  code
}
