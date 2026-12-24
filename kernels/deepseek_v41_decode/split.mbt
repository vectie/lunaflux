///|
fn split() -> String {
  let sb = StringBuilder()
  let head =
    $|// Short sequences have too few column CTAs for the wide K projections.
    $|// Split only at EXL3 tile boundaries and fold partials in fixed K order.
    $|// N is the number of local output columns, not the packed row stride.
    $|struct Slice {
    $|  int n,k,s,shift;
    $|  __device__ explicit Slice(int width,int rank) {
    $|    int z=gridDim.z;
    $|    n=z==14?1152:width;
    $|    k=z==7?1152:z==8?4096:n==16384||n==4096?1280:n==H?8192:H;
    $|    s=z==8||(z==1&&n<=H)?16:4;
    $|    shift=(z==14||n==16384)?rank*n:0;
    $|  }
    $|};
    $|template<int R,int HB>
    $|__device__ __forceinline__ void mat_split_hb(const char* b,const Matrix* m,const int* ids,const __half* hx,float* tmp,const Pair* p){
    $|  int rank=p->rank;
    $|  if(gridDim.z==8&&blockIdx.z/4!=rank)return;
    $|  Slice a(gridDim.x*128,rank);
    $|  int row=(blockIdx.y/a.s)*R, part=blockIdx.y%a.s;
    $|  int slot=row*gridDim.z+blockIdx.z;
    $|  Matrix d=matrix(m,ids,row);
    $|  if(d.tr<0)return;
    $|  int k=(a.k==8192?4096:a.k)/a.s;
    $|  int ks=k*part+(a.k==8192?rank*4096:0);
    $|  int pitch=a.n==16384?32768:a.n;
    $|  int offset=a.n==16384?a.shift:0;
    $|  const auto w=reinterpret_cast<const unsigned*>(b+d.tr)+(long long)ks*pitch*HB/64;
    $|  const __half* x=hx+(long long)slot*a.k+ks;
    $|  B* out=reinterpret_cast<B*>(tmp+(long long)(slot*a.s+part)*a.n);
    $|  int row_step=gridDim.z*a.s*a.n;
    $|  int hx_stride=gridDim.z*a.s*(a.k==8192?2:1);
    $|  // Use register prefetch only for measured dense decode formats.
    $|  dot_mma<HB,R,true,4,(HB==8||HB==10)>(w,x,nullptr,out,k,pitch,hx_stride,offset,row_step,a.n);
    $|}
    $|template<int R>
    $|__device__ __forceinline__ void mat_split_impl(const char* b,const Matrix* m,const int* ids,const float* hx,float* tmp,const Pair* p){
    $|  int rank=p->rank;
    $|  if(gridDim.z==8&&blockIdx.z/4!=rank)return;
    $|  Slice a(gridDim.x*256,rank);
    $|  int row=(blockIdx.y/a.s)*R, part=blockIdx.y%a.s;
    $|  int slot=row*gridDim.z+blockIdx.z;
    $|  Matrix d=matrix(m,ids,row);
    $|  if(d.tr<0)return;
    $|  int k=(a.k==8192?4096:a.k)/a.s;
    $|  int ks=k*part+(a.k==8192?rank*4096:0);
    $|  int pitch=a.n==16384?32768:a.n;
    $|  int offset=a.n==16384?a.shift:0;
    $|  const auto w=reinterpret_cast<const unsigned*>(b+d.tr)+(long long)ks*pitch*d.bits/64;
    $|  const float* x=hx+slot*a.k+ks;
    $|  B* out=reinterpret_cast<B*>(tmp+(slot*a.s+part)*a.n);
    $|  int row_step=gridDim.z*a.s*a.n;
    $|  int hx_stride=gridDim.z*a.s*(a.k==8192?2:1);
    $|  if(d.bits==5)dot_pair<5,R,true>(w,x,nullptr,out,k,pitch,hx_stride,offset,row_step,a.n);
    $|  else if(d.bits==6)dot_pair<6,R,true>(w,x,nullptr,out,k,pitch,hx_stride,offset,row_step,a.n);
    $|  else if(d.bits==8)dot_pair<8,R,true>(w,x,nullptr,out,k,pitch,hx_stride,offset,row_step,a.n);
    $|  else if(d.bits==10)dot_pair<10,R,true>(w,x,nullptr,out,k,pitch,hx_stride,offset,row_step,a.n);
    $|  else dot_pair<12,R,true>(w,x,nullptr,out,k,pitch,hx_stride,offset,row_step,a.n);
    $|}
    $|OP mat_split(const char* b,const Matrix* m,const int* ids,const float* hx,float* tmp,const Pair* p){mat_split_impl<1>(b,m,ids,hx,tmp,p);}
    $|
  sb.write_string(head)
  // Each bit width and row count has its own split-K kernel.
  for r in [1, 2, 3, 4, 5, 6] {
    for hb in [5, 6, 8, 10, 12] {
      sb.write_string(
        "OP mat_split_\{r}_hb\{hb}(const char* b,const Matrix* m,const int* ids,const __half* hx,float* tmp,const Pair* p){mat_split_hb<\{r},\{hb}>(b,m,ids,hx,tmp,p);}\n",
      )
    }
  }
  let wqb_head =
    $|// Non-split wq_b for decode widths 1..6: grid_x=128 already saturates 48 SMs (2.67 waves),
    $|// eliminating 4x Split-K partial DRAM writes and 43 mat_merge launches per decode step.
    $|template<int R,int HB>
    $|__device__ __forceinline__ void mat_wqb_tp_hb(const char* b,const Matrix* m,const __half* hx,B* y,const Pair* p){
    $|  int shift=int(p->rank)*16384;
    $|  Matrix d=m[0];
    $|  const auto tr=reinterpret_cast<const unsigned*>(b+d.tr);
    $|  const auto sv=reinterpret_cast<const __half*>(b+d.sv)+shift;
    $|  dot_mma<HB,R,false,4,(HB==8||HB==10)>(tr,hx,sv,y+shift,1280,32768,1,shift,32768);
    $|}
    $|
  sb.write_string(wqb_head)
  for r in [1, 2, 3, 4, 5, 6] {
    for hb in [5, 6, 8, 10, 12] {
      sb.write_string(
        "OP mat_wqb_tp_\{r}_hb\{hb}(const char* b,const Matrix* m,const __half* hx,B* y,const Pair* p){mat_wqb_tp_hb<\{r},\{hb}>(b,m,hx,y,p);}\n",
      )
    }
  }
  let tail =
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
    $|  if(d.tr<0)return;
    $|  int width=(z==14||a.n==16384)?2*a.n:a.n;
    $|  __shared__ float scratch[128];
    $|  float v=wht(sum,scratch);
    $|  out[slot*width+a.shift+c]=B((v*(1.f/128.f))*float(reinterpret_cast<const __half*>(b+d.sv)[a.shift+c]));
    $|}
  sb.write_string(tail)
  sb.to_string()
}
