// Offline only. Two 16-byte aligned HB10 trellises, one per CTA.
// Issue the full 7.37 MB as a sensitivity test without artificial delays.
extern "C" __global__ void warm_shared(const char *gate, const char *up) {
  if (threadIdx.x != 0)
    return;
  const char *p = blockIdx.x == 0 ? gate : up;
  constexpr unsigned piece = 16384;
  for (unsigned i = 0; i < 5120 * 1152 * 10 / 16; i += piece)
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(p + i), "r"(piece) : "memory");
}

// Minimal body for graph handoff tests. A changing data dependency and a
// host-visible checksum keep staging, launch and readback observable.
extern "C" __global__ void handoff_step(const unsigned *data, unsigned *output, int index) {
  if (threadIdx.x == 0) {
    unsigned i = (index * 37u) % (2 * 73728 / 4 + 72);
    output[0] = output[0] * 33u + data[i];
  }
}
