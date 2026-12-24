#pragma once
#include <cuda.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
using namespace std;
using P = CUdeviceptr;
#define CU(expr)                                                                                   \
  do {                                                                                             \
    CUresult probe_status = (expr);                                                                \
    if (probe_status) {                                                                            \
      const char *s = nullptr;                                                                     \
      cuGetErrorString(probe_status, &s);                                                          \
      fprintf(stderr, "line %d %s\n", __LINE__, s);                                                \
      exit(2);                                                                                     \
    }                                                                                              \
  } while (0)
constexpr int H = 5120, I = 1152, G = 128;
struct Mem {
  P p;
  size_t bytes;
};
static vector<Mem> pool;
static P alloc(size_t bytes) {
  P p;
  CU(cuMemAlloc(&p, bytes + G));
  CU(cuMemsetD8(p, 0, bytes + G));
  pool.push_back({p, bytes});
  return p;
}
template <class T> void put(P p, const vector<T> &v) {
  CU(cuMemcpyHtoD(p, v.data(), v.size() * sizeof(T)));
}
unsigned state = 431;
unsigned rnd() { return state = 1664525 * state + 1013904223; }
struct Graph {
  CUgraphExec exec = nullptr;
  CUevent marks[10] = {};
  int n = 0;
  void mark(CUstream stream) {
    CU(cuEventCreate(&marks[n], CU_EVENT_DEFAULT));
    CU(cuEventRecordWithFlags(marks[n++], stream, CU_EVENT_RECORD_EXTERNAL));
  }
  void release() {
    CU(cuGraphExecDestroy(exec));
    for (int i = 0; i < n; i++)
      CU(cuEventDestroy(marks[i]));
  }
};
static float us(CUevent a, CUevent b) {
  float ms;
  CU(cuEventElapsedTime(&ms, a, b));
  return 1000 * ms;
}
