///|
/// [8 outputs, 64 K] stores 256 bytes of E2M1 and 32 scale bytes.
/// Gate/up records zip two such tiles, so each warp fetches a contiguous
/// vector per lane. Put the first half of the records in the old gate plane
/// and the rest in up. Global scales keep their original addresses.
fn fp4_warp_bank(
  plan : @precision_ir.ExpertMlpPrecision,
  symbol : String,
) -> String raise {
  let (_, hidden, intermediate, _, _) = plan.geometry()
  let plane = hidden.to_int64() * intermediate.to_int64() / 2L
  let offsets = plan.weight_offsets()
  let span = plane + plane / 8L
  let stride = plan.expert_stride()
  for i, weight in plan.weights() {
    let layout = @precision_ir.packed_buffer_layout(weight.representation())
    guard layout.scales_offset() == Some(plane) &&
      layout.global_scale_offset() == Some(span) &&
      offsets[i] % 16L == 0L &&
      layout.buffer_bytes() == span + 4L &&
      offsets[i] == i.to_int64() * (span + 16L) &&
      stride == 3L * (span + 16L) else {
      raise @precision_ir.PrecisionPlanError::NoImplementation
    }
  }
  let blocks = plane / 256L
  let gate = offsets[0]
  let up = offsets[1]
  let down = offsets[2]
  (
    $|extern "C" __global__ void \{symbol}_prepare_bank(const unsigned char *source,unsigned char *target) {
    $|  const unsigned lane=threadIdx.x%32,g=lane/4,t=lane%4;
    $|  const unsigned long long tid=(unsigned long long)blockIdx.x*blockDim.x+threadIdx.x;
    $|  for(unsigned long long b=tid/32;b<\{blocks}ULL;b+=(gridDim.x*blockDim.x)/32) {
    $|    const unsigned long long i=(b/\{hidden/64}*8+g)*\{hidden/64}+b%\{hidden/64};
    $|    const unsigned long long j=(b/\{intermediate/64}*8+g)*\{intermediate/64}+b%\{intermediate/64};
    $|    const unsigned *a=(const unsigned *)(source+\{gate}ULL+i*32)+t;
    $|    const unsigned *u=(const unsigned *)(source+\{up}ULL+i*32)+t;
    $|    const unsigned *v=(const unsigned *)(source+\{down}ULL+j*32)+t;
    $|    unsigned char *gu=target+(b<\{blocks/2L}ULL?\{gate}ULL:\{up}ULL)+(b%\{blocks/2L}ULL)*576;
    $|    unsigned char *d=target+\{down}ULL+b*288;
    $|    ((uint4 *)gu)[lane]=make_uint4(a[0],a[4],u[0],u[4]);
    $|    ((uint2 *)d)[lane]=make_uint2(v[0],v[4]);
    $|    if(!t) {
    $|      ((uint2 *)(gu+512))[g]=make_uint2(((const unsigned *)(source+\{gate+plane}ULL))[i],((const unsigned *)(source+\{up+plane}ULL))[i]);
    $|      ((unsigned *)(d+256))[g]=((const unsigned *)(source+\{down+plane}ULL))[j];
    $|    }
    $|  }
    $|  if(tid==0) {
    $|    ((uint4 *)(target+\{gate+span}ULL))[0]=make_uint4(((const unsigned *)(source+\{gate+span}ULL))[0],0,0,0);
    $|    ((uint4 *)(target+\{up+span}ULL))[0]=make_uint4(((const unsigned *)(source+\{up+span}ULL))[0],0,0,0);
    $|    ((uint4 *)(target+\{down+span}ULL))[0]=make_uint4(((const unsigned *)(source+\{down+span}ULL))[0],0,0,0);
    $|  }
    $|}
    $|extern "C" __global__ void \{symbol}_prepare_bank_copy(const unsigned char *src,unsigned char *dst) {
    $|  for(unsigned long long i=(unsigned long long)blockIdx.x*blockDim.x+threadIdx.x;i<\{stride/16L}ULL;i+=(unsigned long long)gridDim.x*blockDim.x) {
    $|    ((uint4 *)dst)[i]=((const uint4 *)src)[i];
    $|  }
    $|}
  )
}

///|
/// Preserve K64 order and the original lane assignment, including the high
/// half of a full group. Packed rows always have a zero-padded second half.
fn fp4_warp_body(
  stage : Int32,
  k : Int32,
  n : Int32,
  input_scales : Int64,
  symbol : String,
  slots : Int32,
) -> String {
  let (base, step, consume) = if stage == 2 {
    (
      "w2+(unsigned long long)(column/8)*\{k/64}*288",
      288,
      (
        $|const uint2 b=((const uint2 *)p)[lane];
        $|const unsigned sb=((const unsigned *)(p+256))[g];
        $|\{symbol}_mma(d2,a0,a1,a2,a3,b.x,b.y,scale,sb);
      ),
    )
  } else {
    (
      "(column<\{n/2}?w0:w1)+(unsigned long long)((column%\{n/2})/8)*\{k/64}*576",
      576,
      (
        $|const uint4 b=((const uint4 *)p)[lane];
        $|const uint2 sb=((const uint2 *)(p+512))[g];
        $|\{symbol}_mma(d0,a0,a1,a2,a3,b.x,b.y,scale,sb.x);
        $|\{symbol}_mma(d1,a0,a1,a2,a3,b.z,b.w,scale,sb.y);
      ),
    )
  }
  (
    $|if(local>=0) { // warp-pairs-k64
    $|  const unsigned char *base=\{base};
    $|  const unsigned long long row=group*16+g;
    $|  const unsigned *a=(const unsigned *)(packed+row*\{k/2})+t;
    $|  const unsigned *s=(const unsigned *)(packed+\{input_scales}ULL+(row+(t&1)*8)*\{k/16});
    $|  const bool valid=job_ids[g]>=0, high=job_ids[g+8]>=0;
    $|  #pragma unroll \{2*slots}
    $|  for(int j=0;j<\{k/64};++j) {
    $|    const unsigned char *p=base+j*\{step};
    $|    const unsigned a0=valid?a[j*8]:0, a2=valid?a[j*8+4]:0;
    $|    const unsigned a1=high?a[j*8+\{k}]:0, a3=high?a[j*8+4+\{k}]:0;
    $|    const unsigned scale=s[j];
    $|    \{consume}
    $|  }
    $|}
  )
}
