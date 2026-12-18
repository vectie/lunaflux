///|
/// Private CUDA lowering shared by dense and indirect grouped matrices.
/// Every thread must enter this body. Load expressions bind matrix_row,
/// matrix_column and matrix_inner; callers supply zero for masked operands.
/// Result is a CTA-shared F32 tile. There is no model selection here.
pub fn matrix_tile_body(
  plan : @matrix.MatrixTilePlan,
  input~ : String,
  weight~ : String,
  result~ : String,
  input_vector? : String,
  weight_vector? : String,
  vector_guard~ : String = "true",
  external_scratch~ : Bool = false,
  weight_column_first~ : Bool = false,
) -> String raise @precision.PrecisionPlanError {
  // Expression operands have no address/extent contract for asynchronous
  // copies. Never silently discard an explicitly requested staging policy.
  guard plan.operand_slots() == 1 else { raise NoImplementation }
  let (_, _, inner) = plan.geometry()
  let (m, n, k) = plan.tile()
  let consumer_count = m / 16 * (n / 16)
  let a_offset = if m == 16 { "kk" } else { "(warp/\{n/16})*16*\{k}+kk" }
  let b_column = if m == 16 { "warp" } else { "(warp%\{n/16})" }
  let c_offset = if m == 16 {
    "warp*16"
  } else {
    "(warp/\{n/16})*16*\{n}+(warp%\{n/16})*16"
  }
  guard !weight_column_first || (!external_scratch && weight_vector is None) else {
    raise NoImplementation
  }
  // A transposed bank is read along contiguous output columns, then staged
  // into the consumer's column-major operand. One BF16 WMMA alignment unit
  // of padding breaks the worst power-of-two producer stride.
  let b_pitch = k + (if weight_column_first { 8 } else { 0 })
  let scalar_a =
    $|for(int i=threadIdx.x;i<\{m*k};i+=128) {
    $|  const int matrix_row=i/\{k},matrix_inner=base_k+i%\{k};
    $|  tile_a[i]=matrix_inner<\{inner}?(\{input}):__float2bfloat16_rn(0.0f);
    $|}
  let scalar_b = if weight_column_first {
    (
      $|for(int i=threadIdx.x;i<\{n*k};i+=128) {
      $|  const int matrix_column=i%\{n},matrix_inner=base_k+i/\{n};
      $|  tile_b[matrix_column*\{b_pitch}+i/\{n}]=matrix_inner<\{inner}?(\{weight}):__float2bfloat16_rn(0.0f);
      $|}
    )
  } else {
    (
      $|for(int i=threadIdx.x;i<\{n*k};i+=128) {
      $|  const int matrix_column=i/\{k},matrix_inner=base_k+i%\{k};
      $|  tile_b[i]=matrix_inner<\{inner}?(\{weight}):__float2bfloat16_rn(0.0f);
      $|}
    )
  }
  let load_a = match input_vector {
    Some(load) =>
      (
        $|if(\{vector_guard}) { for(int i=threadIdx.x;i<\{m*k/8};i+=128) {
        $|  const int matrix_row=i/\{k/8},matrix_inner=base_k+(i%\{k/8})*8;
        $|  reinterpret_cast<uint4 *>(tile_a)[i]=matrix_inner<\{inner}?(\{load}):make_uint4(0,0,0,0);
        $|} } else { \{scalar_a} }
      )
    None => scalar_a
  }
  let load_b = match weight_vector {
    Some(load) =>
      (
        $|if(\{vector_guard}) { for(int i=threadIdx.x;i<\{n*k/8};i+=128) {
        $|  const int matrix_column=i/\{k/8},matrix_inner=base_k+(i%\{k/8})*8;
        $|  reinterpret_cast<uint4 *>(tile_b)[i]=matrix_inner<\{inner}?(\{load}):make_uint4(0,0,0,0);
        $|} } else { \{scalar_b} }
      )
    None => scalar_b
  }
  let scratch = if external_scratch {
    ""
  } else {
    "__shared__ __align__(32) __nv_bfloat16 tile_a[\{m*k}], tile_b[\{n*b_pitch}];"
  }
  (
    $|{
    $|  \{scratch}
    $|  nvcuda::wmma::fragment<nvcuda::wmma::accumulator,16,16,16,float> accumulator;
    $|  nvcuda::wmma::fill_fragment(accumulator,0.0f);
    $|  const int warp=threadIdx.x/32;
    $|  for(int base_k=0;base_k<\{inner};base_k+=\{k}) {
    $|    \{load_a}
    $|    \{load_b}
    $|    __syncthreads();
    $|    if(warp<\{consumer_count}) {
    $|    #pragma unroll
    $|    for(int kk=0;kk<\{k};kk+=16) {
    $|      nvcuda::wmma::fragment<nvcuda::wmma::matrix_a,16,16,16,__nv_bfloat16,nvcuda::wmma::row_major> a;
    $|      nvcuda::wmma::fragment<nvcuda::wmma::matrix_b,16,16,16,__nv_bfloat16,nvcuda::wmma::col_major> b;
    $|      nvcuda::wmma::load_matrix_sync(a,tile_a+\{a_offset},\{k});
    $|      nvcuda::wmma::load_matrix_sync(b,tile_b+\{b_column}*16*\{b_pitch}+kk,\{b_pitch});
    $|      nvcuda::wmma::mma_sync(accumulator,a,b,accumulator);
    $|    }
    $|    }
    $|    __syncthreads();
    $|  }
    $|  if(warp<\{consumer_count}) nvcuda::wmma::store_matrix_sync(\{result}+\{c_offset},accumulator,\{n},nvcuda::wmma::mem_row_major);
    $|  __syncthreads();
    $|}
  )
}

///|
pub fn dense_source(
  plan : @matrix.MatrixTilePlan,
  symbol~ : String,
  partial_float32~ : Bool = false,
) -> Bytes raise @precision.PrecisionPlanError {
  if plan.staging() is FragmentPipeline(row_tile~) {
    return fragment_pipeline_source(
      @matrix.MatrixFragmentPipeline::new(plan, row_tile~),
      symbol~,
      partial_float32~,
    )
  }
  @utf8.encode(
    dense_render(plan, symbol~, partial_float32~, device_region=false),
  )
}

///|
/// Retained-only five-port variant. The caller guarantees that no downstream
/// code reads these projections when every complete pool is retained.
pub fn ranked_dense_source(
  plan : @matrix.MatrixTilePlan,
  symbol~ : String,
  pool~ : Int32,
  limit~ : Int32,
) -> Bytes raise @precision.PrecisionPlanError {
  guard pool > 0 &&
    limit > 0 &&
    !(plan.staging() is FragmentPipeline(row_tile=_)) else {
    raise NoImplementation
  }
  @utf8.encode(
    dense_render(
      plan,
      symbol~,
      partial_float32=false,
      device_region=false,
      ranked=(pool, limit),
    ),
  )
}

///|
fn dense_render(
  plan : @matrix.MatrixTilePlan,
  symbol~ : String,
  partial_float32~ : Bool,
  device_region~ : Bool,
  ranked? : (Int32, Int32),
) -> String raise @precision.PrecisionPlanError {
  let (rows, columns, inner) = plan.geometry()
  let (m, n, _) = plan.tile()
  guard (m, n) is ((16, 64) | (32, 32)) else { raise NoImplementation }
  let tile_id = if device_region { "tile_id" } else { "blockIdx.x" }
  let tile_count = if device_region { "tile_count" } else { "gridDim.x" }
  let blocks_n = (columns + n - 1) / n
  let body = if plan.operand_slots() == 2 {
    buffered_dense_body(plan, external_scratch=device_region)
  } else {
    matrix_tile_body(
      plan,
      external_scratch=device_region,
      input="(row_base+matrix_row<live_rows?input[(unsigned long long)(row_base+matrix_row)*\{inner}+matrix_inner]:__float2bfloat16_rn(0.0f))",
      weight="(column_base+matrix_column<\{columns}?weight[(unsigned long long)(column_base+matrix_column)*\{inner}+matrix_inner]:__float2bfloat16_rn(0.0f))",
      result="result",
      vector_guard="(((unsigned long long)input|(unsigned long long)weight)&15ULL)==0ULL",
      input_vector?=if inner % 8 == 0 {
        Some(
          "(row_base+matrix_row<live_rows?*reinterpret_cast<const uint4 *>(input+(unsigned long long)(row_base+matrix_row)*\{inner}+matrix_inner):make_uint4(0,0,0,0))",
        )
      } else {
        None
      },
      weight_vector?=if inner % 8 == 0 {
        Some(
          "(column_base+matrix_column<\{columns}?*reinterpret_cast<const uint4 *>(weight+(unsigned long long)(column_base+matrix_column)*\{inner}+matrix_inner):make_uint4(0,0,0,0))",
        )
      } else {
        None
      },
    )
  }
  let output_type = if partial_float32 { "float" } else { "__nv_bfloat16" }
  let output_value = if partial_float32 {
    "result[i]"
  } else {
    "__float2bfloat16_rn(result[i])"
  }
  let decode = if plan.law() == ShapeAwareFloat32 {
    let body = shape_decode_body(
      inner~,
      columns~,
      maximum_rows=rows,
      tile_id~,
      tile_count~,
      left="__bfloat162float(input[inner])",
      right="__bfloat162float(weight[(unsigned long long)column*\{inner}+inner])",
      publish="output[column]=\{if partial_float32 { "value" } else { "__float2bfloat16_rn(value)" }};",
    )
    let paired = shape_decode_body(
      inner~,
      columns~,
      maximum_rows=rows,
      tile_id~,
      tile_count~,
      left="__bfloat162float(input[inner])",
      right="__bfloat162float(weight[(unsigned long long)column*\{inner}+inner])",
      publish="output[column]=\{if partial_float32 { "value" } else { "__float2bfloat16_rn(value)" }};",
      third=(
        "live_rows==3",
        "__bfloat162float(input[2*\{inner}+inner])",
        "output[2*\{columns}+column]=\{if partial_float32 { "last" } else { "__float2bfloat16_rn(last)" }};",
      ),
      pair=(
        "__bfloat162float(input[\{inner}+inner])",
        "output[\{columns}+column]=\{if partial_float32 { "other" } else { "__float2bfloat16_rn(other)" }};",
      ),
    )
    (
      $|if(live_rows==1) { \{body}
      $| return; }
      $|#ifdef LF_PAIR_DECODE
      $|if(live_rows==2 || live_rows==3) { \{paired}
      $| return; }
      $|#endif
    )
  } else {
    ""
  }
  // Shape-specialized decode only. Adjacent lanes still load adjacent
  // weights. Load a full strip before consuming it to expose independent
  // reads without reassociating the per-lane fold or changing the tree.
  let strip = if device_region &&
    !partial_float32 &&
    plan.law() == ShapeAwareFloat32 &&
    inner % 256 == 0 &&
    inner >= 1024 {
    (
      $|#if defined(LF_COLUMN_PAIR) && defined(LF_PAIR_DECODE)
      $|if(live_rows<=3 && \{columns}%2==0){
      $| // One warp owns two columns. Share the input loads across both
      $| // accumulators without changing the per-lane dot or shuffle order.
      $| const int lane=threadIdx.x%32;
      $| for(int col=2*(tile_id*4+threadIdx.x/32);col<\{columns};col+=tile_count*8){
      $|  float acc[3][2]={};
      $|  const __nv_bfloat16 *w=weight+(unsigned long long)col*\{inner};
      $|  #pragma unroll 4
      $|  for(int k=lane;k<\{inner};k+=32){
      $|   float a=__bfloat162float(w[k]),b=__bfloat162float(w[k+\{inner}]);
      $|   #pragma unroll
      $|   for(int r=0;r<3;r++)if(r<live_rows){
      $|    float x=__bfloat162float(input[r*\{inner}+k]);
      $|    acc[r][0]=__fadd_rn(acc[r][0],__fmul_rn(x,a));
      $|    acc[r][1]=__fadd_rn(acc[r][1],__fmul_rn(x,b));
      $|   }
      $|  }
      $|  #pragma unroll
      $|  for(int r=0;r<3;r++)if(r<live_rows){
      $|   #pragma unroll
      $|   for(int shift=16;shift;shift/=2){
      $|    #pragma unroll
      $|    for(int c=0;c<2;c++)acc[r][c]=__fadd_rn(acc[r][c],__shfl_down_sync(0xffffffffu,acc[r][c],shift));
      $|   }
      $|   if(!lane){
      $|    output[r*\{columns}+col]=__float2bfloat16_rn(acc[r][0]);
      $|    output[r*\{columns}+col+1]=__float2bfloat16_rn(acc[r][1]);
      $|   }
      $|  }
      $| }
      $| return;
      $|}
      $|#endif
      $|#if defined(LF_STRIP_GEMV) && defined(LF_PAIR_DECODE)
      $|if(live_rows<=3){
      $| const int lane=threadIdx.x%32;
      $| for(int col=tile_id*4+threadIdx.x/32;col<\{columns};col+=tile_count*4){
      $|  float acc[3]={};
      $|  const __nv_bfloat16 *w=weight+(unsigned long long)col*\{inner};
      $|  #pragma unroll 1
      $|  for(int k=lane;k<\{inner};k+=256){
      $|   float coeff[8];
      $|   #pragma unroll
      $|   for(int j=0;j<8;j++)coeff[j]=__bfloat162float(w[k+j*32]);
      $|   #pragma unroll
      $|   for(int r=0;r<3;r++)if(r<live_rows){
      $|    #pragma unroll
      $|    for(int j=0;j<8;j++)
      $|     acc[r]=__fadd_rn(acc[r],__fmul_rn(__bfloat162float(input[r*\{inner}+k+j*32]),coeff[j]));
      $|   }
      $|  }
      $|  #pragma unroll
      $|  for(int r=0;r<3;r++)if(r<live_rows){
      $|   #pragma unroll
      $|   for(int shift=16;shift;shift/=2)
      $|    acc[r]=__fadd_rn(acc[r],__shfl_down_sync(0xffffffffu,acc[r],shift));
      $|   if(!lane)output[r*\{columns}+col]=__float2bfloat16_rn(acc[r]);
      $|  }
      $| }
      $| return;
      $|}
      $|#endif
    )
  } else {
    ""
  }
  let qualifier = if device_region {
    "__device__ __forceinline__"
  } else {
    "extern \"C\" __global__"
  }
  let coordinates = if device_region {
    "int tile_id,int tile_count,__nv_bfloat16 *tile_a,__nv_bfloat16 *tile_b,float *result,"
  } else {
    ""
  }
  let direct = if partial_float32 &&
    !device_region &&
    m == 16 &&
    n == 64 &&
    inner % 16 == 0 &&
    columns % 16 == 0 {
    partial_fragment_source(inner, columns)
  } else {
    ""
  }
  let result_scratch = if device_region {
    ""
  } else {
    "__shared__ __align__(32) float result[\{m*n}];"
  }
  let (extra, predicate) = match ranked {
    None => ("", "")
    Some((pool, limit)) =>
      (
        ",const int *positions",
        (
          $|  // CTA-uniform. A mixed window conservatively projects every row.
          $|  bool needed=false;
          $|  for(int r=0;r<live_rows;r++) {
          $|    const int p=positions[r];
          $|    if(p<0 || (p+1LL)/\{pool}>\{limit}){needed=true;break;}
          $|  }
          $|  if(!needed)return;
        ),
      )
  }
  let text =
    $|#include <cuda_bf16.h>
    $|#include <mma.h>
    $|\{qualifier} void \{symbol}(\{coordinates}const int *counts,const __nv_bfloat16 *input,const __nv_bfloat16 *weight,\{output_type} *output\{extra}) {
    $|  const int live_rows=counts[3]; if(live_rows<=0||live_rows>\{rows}) return;
    $|  \{predicate}
    $|  \{strip}
    $|  \{decode}
    $|  \{direct}
    $|  const int row_base=(\{tile_id}/\{blocks_n})*\{m},column_base=(\{tile_id}%\{blocks_n})*\{n};
    $|  if(row_base>=live_rows) return;
    $|  \{result_scratch}
    $|  \{body}
    $|  for(int i=threadIdx.x;i<\{m*n};i+=128) {
    $|    int row=row_base+i/\{n},column=column_base+i%\{n};
    $|    if(row<live_rows&&column<\{columns}) output[(unsigned long long)row*\{columns}+column]=\{output_value};
    $|  }
    $|}
  text
}
