// Standalone diagnostic. Never link or co-run with a measured service.
// nvcc -O3 -std=c++17 -arch=sm_121a glm_device_pulse.cu -o pulse
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <string>
#include <cstdlib>
#include <vector>

#define CUDA(call) do { cudaError_t e = (call); if (e != cudaSuccess) { \
  fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(e)); exit(1); } } while (0)

using U64 = unsigned long long;
struct Sample { U64 start, stop, cycles; unsigned result; };
constexpr int threads = 256, batch = 64;
constexpr unsigned words = 1u << 24; // 256 MiB of uint4
constexpr unsigned cached = 1u << 17; // 2 MiB
constexpr int chain = 65536;

__device__ __forceinline__ U64 timer_ns() {
  U64 t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory");
  return t;
}

// All load passes issue the same number of loads. Only the
// address mask changes between .cg passes. One CTA sample pairs elapsed cycles with device ns.
template<bool math, bool use_l1 = false>
__global__ void pulse(const uint4 *data, unsigned mask, Sample *samples) {
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned sum = 0;
  float f = float(i);
  U64 start = timer_ns(), c = clock64();
  if constexpr (math) {
#pragma unroll 32
    for (int j = 0; j < chain; j++)
      asm volatile("fma.rn.f32 %0,%0,%1,%1;" : "+f"(f) : "f"(1.f));
    sum = unsigned(f);
  } else {
#pragma unroll 4
    for (unsigned j = i; j < words; j += gridDim.x * blockDim.x) {
      uint4 x;
      if constexpr (use_l1)
        asm volatile("ld.global.ca.v4.u32 {%0,%1,%2,%3}, [%4];"
          : "=r"(x.x), "=r"(x.y), "=r"(x.z), "=r"(x.w) : "l"(data + (j & mask)));
      else asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(x.x), "=r"(x.y), "=r"(x.z), "=r"(x.w) : "l"(data + (j & mask)));
      sum += x.x + x.y + x.z + x.w;
    }
  }
  __syncthreads();
  U64 elapsed = clock64() - c, stop = timer_ns();
  if (threadIdx.x == 0) samples[blockIdx.x] = {start, stop, elapsed, sum};
}

// A single active lane makes the next address depend on the loaded word.
// Compare exposed latency with the adjacent many-warp bandwidth samples.
// The large chain crosses the L2 capacity, so includes translation costs.
constexpr unsigned hops = 1024, line_words = 32;
struct Latency { U64 ns[3]; unsigned check; };

__global__ void init_ring(unsigned *data, unsigned lines) {
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  // Full-period LCG on a power of two. Each link is a 128-byte stride
  // multiple and points to a different cache line.
  if (i < lines) data[i * line_words] = ((i * 1664525u + 1013904223u) & (lines-1)) * line_words;
}

__global__ void chase(const unsigned *ring, unsigned start, Latency *out) {
  unsigned pos = 0;
  Latency sample{};
  for (int k=0;k<3;k++) {
    if (k==2) pos=start*line_words;
    U64 begin=timer_ns();
#pragma unroll 8
    for (int j=0;j<hops;j++) {
      if (!k) asm volatile("ld.global.ca.u32 %0,[%1];":"=r"(pos):"l"(ring+pos));
      else asm volatile("ld.global.cg.u32 %0,[%1];":"=r"(pos):"l"(ring+pos));
    }
    sample.ns[k]=timer_ns()-begin;
    if (!k) sample.check=pos;
    if (k==1) {
      sample.check |= pos;
      ring += 16384/sizeof(unsigned);
    }
  }
  sample.check ^= pos;
  *out=sample;
}

int main(int argc, char **argv) {
  char *end = nullptr;
  bool latency = argc == 3 && std::string(argv[2]) == "latency";
  bool cache_only = argc == 3 && std::string(argv[2]) == "cache";
  bool levels = latency || cache_only || (argc == 3 && std::string(argv[2]) == "levels");
  long seconds = (argc == 2 || levels) ? strtol(argv[1], &end, 10) : 0;
  if (seconds < 1 || seconds > 600 || *end) return 2;
  cudaDeviceProp prop{};
  CUDA(cudaGetDeviceProperties(&prop, 0));
  int blocks = 4 * prop.multiProcessorCount;
  size_t count = size_t(3) * batch * blocks;
  std::vector<Sample> host(count);
  std::vector<double> mhz(blocks);
  uint4 *data;
  Sample *dev;
  CUDA(cudaMalloc(&data, words * sizeof(uint4)));
  CUDA(cudaMalloc(&dev, count * sizeof(Sample)));
  CUDA(cudaMemset(data, 1, words * sizeof(uint4)));
  constexpr unsigned lines=1u<<21;
  unsigned *ring=nullptr;
  Latency *timing=nullptr, results[batch];
  if(latency) {
    CUDA(cudaMalloc(&ring, (lines+128)*128));
    CUDA(cudaMalloc(&timing, batch*sizeof(Latency)));
    init_ring<<<1,128>>>(ring,128);
    init_ring<<<lines/256,256>>>(ring+128*line_words,lines);
    CUDA(cudaGetLastError());
  }
  CUDA(cudaDeviceSynchronize());
  fprintf(stderr, "%s blocks=%d L2=%d\n", prop.name, blocks, prop.l2CacheSize);
  if (latency) puts("host_us,device_ns,l1_ns,cache_ns,stream_ns,l1_mhz,cache_mhz,stream_mhz,ca_ps,cg_ps,large_ps");
  else if (cache_only) puts("host_us,device_ns,l1_ns,tiny_cg_ns,cache_ns,l1_mhz,tiny_cg_mhz,cache_mhz");
  else if (levels) puts("host_us,device_ns,l1_ns,cache_ns,stream_ns,l1_mhz,cache_mhz,stream_mhz");
  else puts("host_us,device_ns,chain_ns,cache_ns,stream_ns,chain_mhz,cache_mhz,stream_mhz");
  using Clock = std::chrono::steady_clock;
  auto begin = Clock::now();
  do {
    for (int i = 0; i < batch; i++) {
      Sample *p = dev + i * 3 * blocks;
      // Same instruction count on all three paths in levels mode. 16 KiB
      // repeatedly read with .ca fits in a single SM cache.
      if (levels) pulse<false, true><<<blocks, threads>>>(data, 1023, p);
      else pulse<true><<<blocks, threads>>>(data, 0, p);
      pulse<false><<<blocks, threads>>>(data, cache_only ? 1023 : cached - 1, p + blocks);
      pulse<false><<<blocks, threads>>>(data, cache_only ? cached - 1 : words - 1, p + 2 * blocks);
      if(latency) chase<<<1,1>>>(ring,i,timing+i);
    }
    CUDA(cudaGetLastError());
    CUDA(cudaMemcpy(host.data(), dev, count * sizeof(Sample), cudaMemcpyDeviceToHost));
    if(latency) CUDA(cudaMemcpy(results,timing,sizeof(results),cudaMemcpyDeviceToHost));
    auto wall = std::chrono::duration_cast<std::chrono::microseconds>(
      std::chrono::system_clock::now().time_since_epoch()).count();
    U64 last = 0;
    for (int b = 0; b < blocks; b++) last = std::max(last, host[count-1-b].stop);
    for (int i = 0; i < batch; i++) {
      U64 t = 0, duration[3];
      double freq[3];
      for (int k = 0; k < 3; k++) {
        U64 lo = ~0ULL, hi = 0;
        for (int b = 0; b < blocks; b++) {
          auto &s = host[(i * 3 + k) * blocks + b];
          unsigned n = (words - 1 - b * threads) / (blocks * threads) + 1;
          if (s.stop <= s.start || s.result != ((k || levels) ? n * 0x04040404u : b * threads + chain))
            return 3;
          lo = std::min(lo, s.start);
          hi = std::max(hi, s.stop);
          mhz[b] = 1000.0 * s.cycles / (s.stop - s.start);
        }
        if (!k) t = lo;
        duration[k] = hi - lo;
        auto mid = mhz.begin() + blocks / 2;
        std::nth_element(mhz.begin(), mid, mhz.end());
        freq[k] = *mid;
      }
      // Host time is approximate, anchored at batch completion after D2H.
      printf("%lld,%llu,%llu,%llu,%llu,%.1f,%.1f,%.1f",
        (long long)wall - (long long)((last - t) / 1000), t,
        duration[0], duration[1], duration[2], freq[0], freq[1], freq[2]);
      if(latency) {
        unsigned next=i;
        for(unsigned j=0;j<hops;j++) next=(next*1664525u+1013904223u)&(lines-1);
        if(results[i].check!=next*line_words) return 4;
        for(auto dt:results[i].ns) printf(",%llu",dt*1000/hops);
      }
      putchar('\n');
    }
  } while (Clock::now() - begin < std::chrono::seconds(seconds));
  if(latency) { CUDA(cudaFree(timing)); CUDA(cudaFree(ring)); }
  CUDA(cudaFree(dev));
  CUDA(cudaFree(data));
  return 0;
}
