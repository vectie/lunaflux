#!/bin/sh
# Run on a CUDA test host with nvcc and Compute Sanitizer on PATH.
# This exercises the actual generated helpers, without a model or a RoCE peer.
set -eu
if [ "$#" -ne 2 ]; then
  echo "usage: $0 DEEPSEEK_SERVICE_EXECUTABLE SM_TARGET" >&2
  exit 2
fi
work=$(mktemp -d "${TMPDIR:-/tmp}/lf-1214.XXXXXX")
trap 'rm -rf "$work"' EXIT
"$1" export "$work/forward.cu"
# The two helpers are portable to pre-BF16 devices. Exclude the full model's
# SM-specific kernels from this probe. Missing declarations fail compilation.
awk '
  /^struct Packet / { print "template<int HB>"; packet=1 }
  packet { print }
  packet && /^};/ { packet=0 }
  /^__device__ __forceinline__ void make_jobs\(/ { jobs=1 }
  jobs && /^OP group_experts\(/ { jobs=0 }
  jobs { print }
' "$work/forward.cu" > "$work/helpers.cuh"
cat > "$work/probe.cu" <<'CUDA'
#include <cuda_fp16.h>
#include <cstdio>
#include "helpers.cuh"

#define CHECK(call) do { \
  cudaError_t status = (call); \
  if (status != cudaSuccess) { \
    fprintf(stderr, "%s failed: %s\n", #call, cudaGetErrorString(status)); \
    return 1; \
  } \
} while (0)

// Read each circular state one bit at a time, independently of Packet.
template<int HB>
__global__ void packets(const unsigned* t, unsigned* errors) {
  int lane = threadIdx.x;
  t += 4 * HB * blockIdx.x;
  unsigned frag[4];
  Packet<HB>(t, lane).fragments(frag);
  for (int i = 0; i < 8; ++i) {
    int end = ((8*lane + i + 1)*HB)/2;
    unsigned z = 0;
    for (int b = end - 16; b < end; ++b) {
      int p = (b + 128*HB) % (128*HB);
      z = 2*z + ((t[p/32] >> (31 - p%32)) & 1);
    }
    unsigned w = z * 0x83DCD12Du;
    float h = float(1024 + (w&255) + ((w>>8)&255) + ((w>>16)&255) + (w>>24));
    unsigned ref = __half_as_ushort(__float2half(fmaf(h, 0.00676727294921875f, -10.3828125f)));
    if (((frag[i/2] >> (16*(i&1))) & 65535) != ref) atomicAdd(errors, 1);
  }
}

constexpr int tiles = 4096;
constexpr int jobs = 128 * 6;
constexpr int cases = 512;
struct Batch {
  int ids[jobs], expert[jobs], count[jobs], members[jobs*8];
};

__global__ void route(Batch* batches) {
  auto& b = batches[blockIdx.x];
  make_jobs(b.ids, b.expert, b.count, b.members, blockIdx.x%128 + 1);
}

// Each top-six row has distinct experts. Include padded three-way drafts,
// repeated experts spanning all 32 rows and completely disjoint picks.
bool valid(const Batch& b, int size) {
  int seen[jobs] = {}, last = -1;
  int expected[384] = {}, actual[384] = {};
  for (int i = 0; i < size; ++i) if (b.ids[i] >= 0) ++expected[b.ids[i]];
  for (int j = 0; j < size; ++j) {
    int e = b.expert[j];
    if (e == -1) continue;
    if (e < 0 || e >= 384 || b.count[j] < 1 || b.count[j] > 8) return false;
    ++actual[e];
    for (int m = 0; m < b.count[j]; ++m) {
      int k = b.members[8*j + m];
      if (k < 0 || k >= size || b.ids[k] != e || seen[k]++) return false;
      if (m == 0) {
        if (last >= k) return false;
        last = k;
      }
    }
  }
  for (int i = 0; i < size; ++i) if (seen[i] != int(b.ids[i] >= 0)) return false;
  for (int e = 0; e < 384; ++e) if (actual[e] != (expected[e]+7)/8) return false;
  return true;
}

int main() {
  constexpr int words = tiles*4*12;
  unsigned *table, *counter, errors = ~0u;
  CHECK(cudaMalloc(&counter, sizeof(errors)));
  CHECK(cudaMemset(counter, 0, sizeof(errors)));
  CHECK(cudaMalloc(&table, 4*words));
  auto host = new unsigned[words];
  unsigned x = 8123887u;
  for (int i = 0; i < words; ++i) {
    x ^= x >> 16;
    x *= 0x9e3779b9U;
    x ^= x >> 16;
    host[i] = x;
  }
  CHECK(cudaMemcpy(table, host, 4*words, cudaMemcpyHostToDevice));
  delete[] host;
  packets<5><<<tiles,32>>>(table, counter);
  packets<6><<<tiles,32>>>(table, counter);
  packets<8><<<tiles,32>>>(table, counter);
  packets<10><<<tiles,32>>>(table, counter);
  packets<12><<<tiles,32>>>(table, counter);
  CHECK(cudaMemcpy(&errors, counter, sizeof(errors), cudaMemcpyDeviceToHost));
  CHECK(cudaFree(table));
  CHECK(cudaFree(counter));
  if (errors) { fprintf(stderr, "%u EXL3 mismatches\n", errors); return 1; }

  Batch* device;
  auto input = new Batch[cases]();
  for (int i = 0; i < cases; ++i) {
    int rows = i%128 + 1;
    for (int j = 0; j < rows*6; ++j) {
      int e = (j/6*(i/128) + j%6*83 + i/256) % 384;
      if (i/128 == 1 && j%6 >= 3) e = -1;
      if (i/128 == 2) e = 383 - (j % 384);
      input[i].ids[j] = e;
    }
  }
  size_t bytes = cases*sizeof(Batch);
  CHECK(cudaMalloc(&device, bytes));
  CHECK(cudaMemcpy(device, input, bytes, cudaMemcpyHostToDevice));
  route<<<cases,256>>>(device);
  CHECK(cudaMemcpy(input, device, bytes, cudaMemcpyDeviceToHost));
  CHECK(cudaFree(device));
  for (int i = 0; i < cases; ++i) {
    if (!valid(input[i], (i%128+1)*6)) {
      fprintf(stderr, "invalid routing for batch %d\n", i);
      return 1;
    }
  }
  delete[] input;
  printf("%d EXL3 values and %d expert batches passed\n", 5*tiles*256, cases);
}
CUDA
nvcc -std=c++17 -arch="$2" -O3 "$work/probe.cu" -o "$work/probe"
for mode in memcheck initcheck racecheck synccheck; do
  set -- --tool "$mode" --error-exitcode=1
  if [ "$mode" = memcheck ]; then set -- "$@" --leak-check full; fi
  compute-sanitizer "$@" "$work/probe"
done
