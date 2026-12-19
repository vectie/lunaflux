///|
/// Super-op CUDA lowering for `FusedKdaStep` (causal short conv Q/K/V +
/// recurrent delta in 1 launch), eliminating 3 kernel launches and 3
/// intermediate Q/K/V DRAM round-trips per KDA layer across all 34 KDA layers.
pub fn fused_kda_step_source(
  symbol~ : String,
  heads~ : Int32,
  keys~ : Int32,
  values~ : Int32,
  kernel~ : Int32,
  rows~ : Int32,
  sequences~ : Int32 = 1,
  slots~ : Int32 = 1,
  retain_first~ : Bool = false,
  epsilon~ : String = "1.0e-6f",
) -> Bytes {
  let history = kernel - 1
  let channels = heads * keys
  let live_slots = if retain_first { 1 } else { slots }
  let conv_checkpoint = if retain_first {
    let cond = if slots == 2 {
      "if(live==2&&row==0)"
    } else {
      "if(live<=3&&row+1<live)"
    }
    (
      $|      \{cond} {
      $|        #pragma unroll
      $|        for(int lag=0;lag<\{history};++lag) {
      $|          const unsigned long long c_off=(unsigned long long)(row+1)*\{channels}ULL*\{history}ULL+cs_base+lag;
      $|          conv_s_q[c_off]=pq[lag];
      $|          conv_s_k[c_off]=pk[lag];
      $|          conv_s_v[c_off]=pv[lag];
      $|        }
      $|      }
    )
  } else {
    ""
  }
  let delta_checkpoint = if retain_first {
    let cond = if slots == 2 {
      "if(live==2&&row==0)"
    } else {
      "if(live<=3&&row+1<live)"
    }
    (
      $|      \{cond} {
      $|        #pragma unroll
      $|        for(int k=0;k<\{keys};++k)
      $|          delta_state[(unsigned long long)(row+1)*\{heads}ULL*\{keys}ULL*\{values}ULL+ds_base+(unsigned long long)k*\{values}ULL+lane]=memory_state[k];
      $|      }
    )
  } else {
    ""
  }
  let text =
    $|// LF_REGION_BEGIN kda
    $|#include <cuda_bf16.h>
    $|#include <stdint.h>
    $|#include <math.h>
    $|extern "C" __global__ void \{symbol}(
    $|  const int *counts, const int *offsets, const int *slots, const int *reset,
    $|  const __nv_bfloat16 *q_in, const __nv_bfloat16 *k_in, const __nv_bfloat16 *v_in,
    $|  const __nv_bfloat16 *conv_w_q, const __nv_bfloat16 *conv_w_k, const __nv_bfloat16 *conv_w_v,
    $|  __nv_bfloat16 *conv_s_q, __nv_bfloat16 *conv_s_k, __nv_bfloat16 *conv_s_v,
    $|  const float *log_decay, const __nv_bfloat16 *beta,
    $|  float *delta_state, __nv_bfloat16 *output
    $|) {
    $|  const int sequences=counts[2], live=counts[3], sequence=blockIdx.x, head=blockIdx.y, lane=threadIdx.x;
    $|  if(sequences<=0||sequences>\{sequences}||live<=0||live>\{rows}||sequence>=sequences||head>=\{heads}) return;
    $|  const int begin=offsets[sequence], end=offsets[sequence+1], slot=slots[sequence];
    $|  if(begin<0||end<=begin||end>live||slot<0||slot>=\{live_slots}) return;
    $|  const int is_reset=reset[sequence];
    $|  const unsigned long long ch=(unsigned long long)head*\{keys}ULL+lane;
    $|  const unsigned long long cs_base=((unsigned long long)slot*\{channels}ULL+ch)*\{history}ULL;
    $|  const unsigned long long ds_base=((unsigned long long)slot*\{heads}ULL+head)*\{keys}ULL*\{values}ULL;
    $|  __nv_bfloat16 wq[\{kernel}], wk[\{kernel}], wv[\{kernel}];
    $|  __nv_bfloat16 pq[\{history}], pk[\{history}], pv[\{history}];
    $|  if(lane<\{keys}) {
    $|    #pragma unroll
    $|    for(int lag=0;lag<\{kernel};++lag) {
    $|      wq[lag]=conv_w_q[ch*\{kernel}ULL+lag];
    $|      wk[lag]=conv_w_k[ch*\{kernel}ULL+lag];
    $|      wv[lag]=conv_w_v[ch*\{kernel}ULL+lag];
    $|    }
    $|    #pragma unroll
    $|    for(int lag=0;lag<\{history};++lag) {
    $|      pq[lag]=is_reset?__float2bfloat16_rn(0.f):conv_s_q[cs_base+lag];
    $|      pk[lag]=is_reset?__float2bfloat16_rn(0.f):conv_s_k[cs_base+lag];
    $|      pv[lag]=is_reset?__float2bfloat16_rn(0.f):conv_s_v[cs_base+lag];
    $|    }
    $|  }
    $|  float memory_state[\{keys}];
    $|  if(lane<\{values}) {
    $|    #pragma unroll
    $|    for(int k=0;k<\{keys};++k)
    $|      memory_state[k]=is_reset?0.f:delta_state[ds_base+(unsigned long long)k*\{values}ULL+lane];
    $|  }
    $|  __shared__ float q[\{keys}], kn[\{keys}], decay[\{keys}], qinv, kinv, b;
    $|  const float qscale=rsqrtf(\{keys}.0f);
    $|  for(int row=begin;row<end;++row) {
    $|    const unsigned long long cell=(unsigned long long)row*\{channels}ULL+ch;
    $|    float v_val=0.f;
    $|    if(lane<\{keys}) {
    $|      const __nv_bfloat16 cq=q_in[cell], ck=k_in[cell], cv=v_in[cell];
    $|      float sq=0.f, sk=0.f, sv=0.f;
    $|      #pragma unroll
    $|      for(int lag=0;lag<\{history};++lag) {
    $|        sq=__fadd_rn(sq,__fmul_rn(__bfloat162float(pq[lag]),__bfloat162float(wq[lag])));
    $|        sk=__fadd_rn(sk,__fmul_rn(__bfloat162float(pk[lag]),__bfloat162float(wk[lag])));
    $|        sv=__fadd_rn(sv,__fmul_rn(__bfloat162float(pv[lag]),__bfloat162float(wv[lag])));
    $|      }
    $|      sq=__fadd_rn(sq,__fmul_rn(__bfloat162float(cq),__bfloat162float(wq[\{history}])));
    $|      sk=__fadd_rn(sk,__fmul_rn(__bfloat162float(ck),__bfloat162float(wk[\{history}])));
    $|      sv=__fadd_rn(sv,__fmul_rn(__bfloat162float(cv),__bfloat162float(wv[\{history}])));
    $|      #pragma unroll
    $|      for(int lag=0;lag<\{history - 1};++lag) { pq[lag]=pq[lag+1]; pk[lag]=pk[lag+1]; pv[lag]=pv[lag+1]; }
    $|      pq[\{history - 1}]=cq; pk[\{history - 1}]=ck; pv[\{history - 1}]=cv;
    $|\{conv_checkpoint}
    $|      q[lane]=__bfloat162float(__float2bfloat16_rn(__fdiv_rn(sq,__fadd_rn(1.f,expf(-sq)))));
    $|      kn[lane]=__bfloat162float(__float2bfloat16_rn(__fdiv_rn(sk,__fadd_rn(1.f,expf(-sk)))));
    $|      v_val=__bfloat162float(__float2bfloat16_rn(__fdiv_rn(sv,__fadd_rn(1.f,expf(-sv)))));
    $|      decay[lane]=expf(log_decay[cell]);
    $|    }
    $|    __syncthreads();
    $|    if(lane==0) {
    $|      float qs=0.f, ks=0.f;
    $|      for(int k=0;k<\{keys};++k) { qs=__fadd_rn(qs,__fmul_rn(q[k],q[k])); ks=__fadd_rn(ks,__fmul_rn(kn[k],kn[k])); }
    $|      qinv=rsqrtf(__fadd_rn(qs,\{epsilon}));
    $|      kinv=rsqrtf(__fadd_rn(ks,\{epsilon}));
    $|      b=__bfloat162float(beta[(unsigned long long)row*\{heads}ULL+head]);
    $|    }
    $|    __syncthreads();
    $|    if(lane<\{keys}) { q[lane]=__fmul_rn(__fmul_rn(q[lane],qinv),qscale); kn[lane]=__fmul_rn(kn[lane],kinv); }
    $|    __syncthreads();
    $|    if(lane<\{values}) {
    $|      float read=0.f;
    $|      #pragma unroll
    $|      for(int k=0;k<\{keys};++k) { memory_state[k]=__fmul_rn(memory_state[k],decay[k]); read=__fadd_rn(read,__fmul_rn(memory_state[k],kn[k])); }
    $|      const float delta=__fmul_rn(__fsub_rn(v_val,read),b);
    $|      float result=0.f;
    $|      #pragma unroll
    $|      for(int k=0;k<\{keys};++k) { memory_state[k]=__fadd_rn(memory_state[k],__fmul_rn(kn[k],delta)); result=__fadd_rn(result,__fmul_rn(memory_state[k],q[k])); }
    $|      output[cell]=__float2bfloat16_rn(result);
    $|\{delta_checkpoint}
    $|    }
    $|    if(row+1<end) __syncthreads();
    $|  }
    $|  if(lane<\{keys}) {
    $|    #pragma unroll
    $|    for(int lag=0;lag<\{history};++lag) { conv_s_q[cs_base+lag]=pq[lag]; conv_s_k[cs_base+lag]=pk[lag]; conv_s_v[cs_base+lag]=pv[lag]; }
    $|  }
    $|  if(lane<\{values}) {
    $|    #pragma unroll
    $|    for(int k=0;k<\{keys};++k) delta_state[ds_base+(unsigned long long)k*\{values}ULL+lane]=memory_state[k];
    $|  }
    $|}
    $|// LF_REGION_END
  @utf8.encode(text)
}

///|
/// Emit `FusedKdaStep` super-op CUDA source when the block satisfies the
/// symmetric ordered KDA contract; returns `None` to fall back to separate
/// convolution + delta kernels for asymmetric or chunk-triangular schedules.
fn fused_kda_step_plan_source(
  plan : @precision.RecurrentBlockPrecision,
  symbol~ : String,
  retain_first~ : Bool = false,
) -> Bytes? {
  let delta = plan.delta()
  let conv = plan.convolution()
  let (heads, keys, values) = delta.geometry()
  let (channels, kernel) = conv.geometry()
  let (rows, sequences, slots) = delta.capacity()
  if !(delta.evaluation() is OrderedTokenFloat32) ||
    keys != values ||
    heads.to_int64() * keys.to_int64() != channels.to_int64() ||
    keys > 256 ||
    kernel < 2 ||
    kernel > 32 ||
    delta.query_key_head_count() != heads ||
    !(delta.decay_layout() is PerKeyComponent) ||
    !(conv.projection_boundary() is Float32BeforeSilu) ||
    delta.capacity() != conv.capacity() {
    return None
  }
  let epsilon = @literal.canonical_cuda_float_literal(
    delta.normalization_epsilon(),
  )
  Some(
    fused_kda_step_source(
      symbol~,
      heads~,
      keys~,
      values~,
      kernel~,
      rows~,
      sequences~,
      slots~,
      retain_first~,
      epsilon~,
    ),
  )
}
