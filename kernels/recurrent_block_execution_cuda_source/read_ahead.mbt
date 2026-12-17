///|
/// Size is part of the AOT symbol. Zero is a launch-only control that
/// preserves the same fork, grid and join as the reading variant.
pub fn read_ahead_symbol(bytes : Int32) -> Bytes {
  @utf8.encode("recurrent_read_ahead_\{bytes}")
}

///|
pub fn read_ahead_source(bytes : Int32) -> Bytes {
  let code = if bytes == 0 {
    "asm volatile(\"\");"
  } else {
    (
      $|for (int i=blockIdx.x*blockDim.x+threadIdx.x; i<\{bytes/16}; i+=gridDim.x*blockDim.x) {
      $|  uint4 v;
      $|  asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
      $|    : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "l"(weights+i) : "memory");
      $|}
    )
  }
  @utf8.encode(
    (
      $|
      $|extern "C" __global__ void recurrent_read_ahead_\{bytes}(const uint4 *weights) {
      $|  \{code}
      $|}
    ),
  )
}
