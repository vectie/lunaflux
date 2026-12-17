// Offline-only check of the actual two generated entry points in a GLM AOT.
// The CPU oracle does not call the generated code. No NCCL timing claim.
#include <cuda.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static void check(CUresult result) {
  if (result == CUDA_SUCCESS) return;
  const char *message = nullptr;
  cuGetErrorString(result, &message);
  std::fprintf(stderr, "%s\n", message ? message : "CUDA driver error");
  std::exit(2);
}

template<typename T>
static CUdeviceptr upload(const std::vector<T> &x) {
  CUdeviceptr out;
  check(cuMemAlloc(&out, x.size() * sizeof(T)));
  check(cuMemcpyHtoD(out, x.data(), x.size() * sizeof(T)));
  return out;
}

static uint16_t round_bf16(float x) {
  uint32_t bits;
  std::memcpy(&bits, &x, sizeof(bits));
  return uint16_t((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

int main(int argc, char **argv) {
  if (argc != 2) return 1;
  check(cuInit(0));
  CUdevice gpu;
  CUcontext ctx;
  check(cuDeviceGet(&gpu, 0));
  check(cuDevicePrimaryCtxRetain(&ctx, gpu));
  check(cuCtxSetCurrent(ctx));
  CUmodule mod;
  check(cuModuleLoad(&mod, argv[1]));
  CUfunction fold, publish;
  check(cuModuleGetFunction(&fold, mod, "glm_moe_combine_3_local_f32"));
  check(cuModuleGetFunction(&publish, mod, "glm_moe_combine_3_publish_f32"));

  constexpr int rows = 32, h = 4096, n = 8, cells = rows*h;
  std::vector<int> ids(rows*n), control(5);
  std::vector<float> weights(rows*n), down(cells*n), shared(cells), result(cells);
  std::vector<uint16_t> rounded(cells);
  for (int i=0; i<rows*n; ++i) {
    ids[i] = ((i%8)*3+1)%8 + (i/n)*8;
    weights[i] = float((i*13)%31 + 1) / 137.f;
  }
  for (int i=0; i<cells*n; ++i)
    down[i] = float((i*19)%521 - 210) / 23.f;
  for (int i=0; i<cells; ++i)
    shared[i] = float((i*17)%283 - 121) / 123.f;

  auto c=upload(control), ix=upload(ids), w=upload(weights), d=upload(down);
  auto s=upload(shared), sum=upload(result), out=upload(rounded);
  void *in_args[] = {&c,&ix,&w,&d,&s,&sum};
  void *out_args[] = {&c,&sum,&out};
  for (int live : {0,1,3,15,16,17,31,32,33}) {
    control[3]=live;
    check(cuMemcpyHtoD(c,control.data(),20));
    check(cuMemsetD32(sum,0x40000000u,cells));
    check(cuMemsetD16(out,0xdead,cells));
    check(cuLaunchKernel(fold,cells/256,1,1,256,1,1,0,nullptr,in_args,nullptr));
    check(cuLaunchKernel(publish,cells/256,1,1,256,1,1,0,nullptr,out_args,nullptr));
    check(cuMemcpyDtoH(result.data(),sum,cells*4));
    check(cuMemcpyDtoH(rounded.data(),out,cells*2));
    for (int row=0; row<rows; ++row) {
      int slots[n];
      for (int j=0;j<n;++j) slots[j]=row*n+j;
      std::sort(slots,slots+n,[&](int a,int b){return ids[a]<ids[b];});
      for (int col=0;col<h;++col) {
        const int i=row*h+col;
        float ref=2.f;
        uint16_t bf=0xdead;
        if (row<live && live<=rows) {
          ref=0;
          for (int job : slots) ref += weights[job]*down[job*h+col];
          ref += shared[i];
          bf=round_bf16(ref);
        }
        if (std::memcmp(&ref,&result[i],4)!=0 || rounded[i]!=bf) {
          std::fprintf(stderr,"mismatch live=%d cell=%d\n",live,i);
          return 3;
        }
      }
    }
  }
  for (auto p : {c,ix,w,d,s,sum,out}) check(cuMemFree(p));
  check(cuModuleUnload(mod));
  check(cuDevicePrimaryCtxRelease(gpu));
  std::puts("GLM local F32 fold and BF16 publish: exact, 9 cases including tails");
}
