///|
/// Each warp owns 16 columns by 16 rows of an FP32 partial. The K16
/// recurrence matches WMMA. Never route the single-row scalar law here.
fn partial_fragment_source(inner : Int32, columns : Int32) -> String {
  (
    $|#ifdef LF_DIRECT_PARTIAL
    $|if(live_rows>1 && (((unsigned long long)input|(unsigned long long)weight)&3ULL)==0) {
    $| const int lane=threadIdx.x%32,g=lane/4,t=lane%4;
    $| constexpr int panels=\{columns/16};
    $| for(int job=blockIdx.x*4+threadIdx.x/32;job<panels*((live_rows+15)/16);job+=gridDim.x*4){
    $|  const int row=job/panels*16+g,col=job%panels*16;
    $|  float d[2][4]={};
    $|  #pragma unroll 4
    $|  for(int k=t*2;k<\{inner};k+=16){
    $|   unsigned a[4]={};
    $|   #pragma unroll
    $|   for(int i=0;i<2;i++)if(row+i*8<live_rows){
    $|    const unsigned *x=(const unsigned*)(input+(row+i*8)*\{inner}ULL+k);
    $|    a[i]=x[0];a[i+2]=x[4];
    $|   }
    $|   #pragma unroll
    $|   for(int j=0;j<2;j++){
    $|    const unsigned *b=(const unsigned*)(weight+(col+j*8+g)*\{inner}ULL+k);
    $|    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
    $|      : "+f"(d[j][0]),"+f"(d[j][1]),"+f"(d[j][2]),"+f"(d[j][3])
    $|      : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b[0]),"r"(b[4]));
    $|   }
    $|  }
    $|  #pragma unroll
    $|  for(int j=0;j<2;j++){
    $|   #pragma unroll
    $|   for(int i=0;i<4;i++)if(row+i/2*8<live_rows)
    $|    output[(row+i/2*8)*\{columns}ULL+col+j*8+t*2+i%2]=d[j][i];
    $|  }
    $| }
    $| return;
    $|}
    $|#endif
  )
}
