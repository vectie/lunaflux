// Driver-only sensitivity test. No model, peer, model files or serving code.
// The CPU clock includes packing. Graph nodes preserve a serial dependency,
// not model arithmetic. Timings here are not end-to-end throughput.
#include <cuda.h>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <vector>
#include <unistd.h>
using namespace std;
#define CU(call)                                                                                   \
  do {                                                                                             \
    auto status = (call);                                                                          \
    if (status) {                                                                                  \
      const char *why = nullptr;                                                                   \
      cuGetErrorString(status, &why);                                                              \
      fprintf(stderr, "%d %s\n", __LINE__, why);                                                   \
      exit(2);                                                                                     \
    }                                                                                              \
  } while (0)
using Clock = chrono::steady_clock;
using Time = Clock::time_point;
static double elapsed(Time t) { return chrono::duration<double, micro>(Clock::now() - t).count(); }
constexpr int bytes = 2 * 73728 + 3 * 96;
constexpr int words = bytes / 4;
using Data = array<unsigned, words>;
using Result = array<unsigned, 11>;
constexpr int lengths[] = {73728, 73728, 96, 96, 96};

static unsigned check(int count, const Data &buffer) {
  unsigned acc = 0;
  for (int i = 0; i < count; i++)
    acc = acc * 33u + buffer[i * 37 % words];
  return acc;
}

int main(int argc, char **argv) {
  bool forked = argc == 2 && !strcmp(argv[1], "fork");
  bool instrument = forked || (argc == 2 && !strcmp(argv[1], "launch"));
  if (argc != 1 && !instrument)
    return 1;
  CU(cuInit(0));
  CUdevice dev;
  CUcontext ctx;
  CU(cuDeviceGet(&dev, 0));
  CU(cuDevicePrimaryCtxRetain(&ctx, dev));
  CU(cuCtxSetCurrent(ctx));
  CUstream s;
  CU(cuStreamCreate(&s, CU_STREAM_NON_BLOCKING));
  CUmodule mod;
  CUfunction fn;
  CU(cuModuleLoad(&mod, "handoff.cubin"));
  CU(cuModuleGetFunction(&fn, mod, "handoff_step"));
  CUdeviceptr x, y;
  CU(cuMemAlloc(&x, bytes));
  CU(cuMemAlloc(&y, sizeof(Result)));
  char *locked;
  CU(cuMemHostAlloc((void **)&locked, bytes, CU_MEMHOSTALLOC_PORTABLE));
  Data src{}, slab{}, back{};
  vector<vector<char>> chunks;
  for (int i = 0; i < words; i++)
    src[i] = 0xa7c391u * unsigned(i + 1);
  int pos = 0;
  for (auto len : lengths) {
    auto first = (char *)src.data() + pos;
    chunks.emplace_back(first, first + len);
    pos += len;
  }
  CU(cuMemcpyHtoD(x, src.data(), bytes));
  auto transfer = [&](int mode) {
    char *buf = mode == 2 ? locked : (char *)slab.data();
    int off = 0;
    for (auto &v : chunks) {
      if (!mode)
        CU(cuMemcpyHtoD(x + off, v.data(), v.size()));
      else
        memcpy(buf + off, v.data(), v.size());
      off += v.size();
    }
    if (mode == 1)
      CU(cuMemcpyHtoD(x, buf, bytes));
    if (mode == 2)
      CU(cuMemcpyHtoDAsync(x, buf, bytes, s));
    CU(cuCtxSynchronize());
  };
  // 32 six-row turns per single interleaved sample. Validate every byte.
  if (!instrument) {
    double times[3] = {};
    for (int mode = 0; mode < 3; mode++)
      transfer(mode);
    for (int i = 0; i < 32; i++)
      for (int j = 0; j < 3; j++) {
        int mode = i % 2 ? 2 - j : j;
        chunks[0][0] = char(i * 3 + j);
        ((char *)src.data())[0] = char(i * 3 + j);
        auto t = Clock::now();
        transfer(mode);
        times[mode] += elapsed(t);
        CU(cuMemcpyDtoH(back.data(), x, bytes));
        if (src != back)
          return 4;
      }
    printf("staging_us five=%.3f packed=%.3f packed_pinned=%.3f\n", times[0] / 32, times[1] / 32,
           times[2] / 32);
  }

  // Separate first build from first submission, then isolate explicit upload.
  auto capture = [&](int count, CUgraphExec &exec, CUevent marker = nullptr) {
    CUgraph g;
    CU(cuStreamBeginCapture(s, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL));
    for (int i = 0; i < count; i++) {
      void *args[] = {&x, &y, &i};
      CU(cuLaunchKernel(fn, 1, 1, 1, 32, 1, 1, 0, s, args, nullptr));
      if (marker && i == 0)
        CU(cuEventRecordWithFlags(marker, s, CU_EVENT_RECORD_EXTERNAL));
    }
    CU(cuStreamEndCapture(s, &g));
    CU(cuGraphInstantiateWithFlags(&exec, g, 0));
    CU(cuGraphDestroy(g));
  };
  auto run = [&](CUgraphExec graph, int count) {
    CU(cuMemsetD32(y, 0, 11));
    CU(cuCtxSynchronize());
    auto t = Clock::now();
    CU(cuGraphLaunch(graph, s));
    CU(cuStreamSynchronize(s));
    double us = elapsed(t);
    Result output{};
    CU(cuMemcpyDtoH(output.data(), y, sizeof(output)));
    if (output.front() != check(count, src))
      exit(5);
    return us;
  };
  CUgraphExec empty;
  capture(1, empty);
  run(empty, 1);
  CU(cuGraphExecDestroy(empty));
  if (instrument) {
    // Compare the same launch boundary with and without the service CUPTI
    // collector. Do not attribute profiler delays to production traffic.
    auto dir = getenv("LF_STEP_TRACE_DIR");
    auto wait_for = [&](const char *name) {
      if (!dir)
        return;
      char f[4096];
      snprintf(f, sizeof(f), "%s/%s", dir, name);
      for (int i = 0; i < 200; i++) {
        if (!access(f, F_OK))
          return;
        usleep(10000);
      }
      exit(7);
    };
    wait_for("armed");
    if (forked) {
      // Match the 6-row target graph counts: 80 parallel mix calls and
      // 79 prefetches. This tests topology, not the real kernel bodies.
      CUstream mix, pf;
      CUevent fork, join;
      CU(cuStreamCreate(&mix, CU_STREAM_NON_BLOCKING));
      CU(cuStreamCreate(&pf, CU_STREAM_NON_BLOCKING));
      CU(cuEventCreate(&fork, CU_EVENT_DISABLE_TIMING));
      CU(cuEventCreate(&join, CU_EVENT_DISABLE_TIMING));
      for (int branching = 0; branching < 2; branching++) {
        vector<int> order[3];
        CU(cuStreamBeginCapture(s, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL));
        auto send = [&](int b, int i) {
          CUstream dst = b == 0 ? s : b == 1 ? mix : pf;
          if (b) {
            CU(cuEventRecord(fork, s));
            CU(cuStreamWaitEvent(dst, fork, 0));
          }
          auto out = y + 4 * b;
          void *a[] = {&x, &out, &i};
          CU(cuLaunchKernel(fn, 1, 1, 1, 32, 1, 1, 0, dst, a, nullptr));
          order[b].push_back(i);
        };
        int i = 0;
        for (int group = 0; group < 80; group++) {
          for (int j = 0; j < 12 + (group < 14); j++)
            send(0, i++);
          if (group < 79)
            send(2 * branching, i++);
          send(branching, i++);
          send(0, i++);
          send(0, i++);
          send(0, i++);
          if (branching) {
            CU(cuEventRecord(join, mix));
            CU(cuStreamWaitEvent(s, join, 0));
          }
        }
        if (i != 1373)
          return 10;
        if (branching) {
          CU(cuEventRecord(join, pf));
          CU(cuStreamWaitEvent(s, join, 0));
        }
        CUgraph g;
        CUgraphExec exec;
        CU(cuStreamEndCapture(s, &g));
        CU(cuGraphInstantiateWithFlags(&exec, g, 0));
        CU(cuGraphDestroy(g));
        double wall = 0;
        for (int turn = 0; turn < 33; turn++) {
          CU(cuMemsetD32(y, 0, 11));
          CU(cuCtxSynchronize());
          CU(cuMemcpyHtoD(x + bytes - 96, (char *)src.data() + bytes - 96, 96));
          auto t = Clock::now();
          CU(cuGraphLaunch(exec, s));
          if (turn)
            wall += elapsed(t);
          CU(cuStreamSynchronize(s));
          Result r;
          CU(cuMemcpyDtoH(r.data(), y, sizeof(r)));
          for (int j = 0; j < 3; j++) {
            unsigned acc = 0;
            for (int a : order[j])
              acc = acc * 33u + src[a * 37 % words];
            if (r[j] != acc)
              return 11;
          }
        }
        printf("branches=%d replay_submit_us=%.3f\n", branching, wall / 32);
        CU(cuGraphExecDestroy(exec));
      }
      CU(cuEventDestroy(fork));
      CU(cuEventDestroy(join));
      CU(cuStreamDestroy(pf));
      CU(cuStreamDestroy(mix));
    } else
      for (int n : {120, 1373, 1574}) {
        CUevent from, to;
        CU(cuEventCreate(&from, 0));
        CU(cuEventCreate(&to, 0));
        CUgraphExec g;
        capture(n, g, to);
        double wall = 0, edge = 0;
        for (int i = 0; i < 33; i++) {
          CU(cuMemsetD32(y, 0, 11));
          CU(cuCtxSynchronize());
          CU(cuEventRecord(from, s));
          auto t = Clock::now();
          CU(cuGraphLaunch(g, s));
          double us = elapsed(t);
          CU(cuStreamSynchronize(s));
          float ms;
          CU(cuEventElapsedTime(&ms, from, to));
          Result r;
          CU(cuMemcpyDtoH(r.data(), y, sizeof(r)));
          if (r.front() != check(n, src))
            return 8;
          if (i == 0)
            printf("nodes=%d first_submit_us=%.3f first_edge_us=%.3f ", n, us, ms * 1000);
          else {
            wall += us;
            edge += ms * 1000;
          }
        }
        printf("replay_submit_us=%.3f replay_edge_us=%.3f\n", wall / 32, edge / 32);
        CU(cuGraphExecDestroy(g));
        CU(cuEventDestroy(from));
        CU(cuEventDestroy(to));
      }
    if (dir) {
      char f[4096];
      snprintf(f, sizeof(f), "%s/finish", dir);
      FILE *flag = fopen(f, "wx");
      if (!flag)
        return 9;
      fclose(flag);
      wait_for("done");
    }
  } else {
    for (int n : {120, 1373, 1574}) {
      CUgraphExec g;
      auto t = Clock::now();
      capture(n, g);
      double create = elapsed(t);
      double first = run(g, n);
      double next = run(g, n);
      CU(cuGraphExecDestroy(g));
      t = Clock::now();
      capture(n, g);
      CU(cuGraphUpload(g, s));
      CU(cuStreamSynchronize(s));
      double init = elapsed(t);
      double ready = run(g, n);
      CU(cuGraphExecDestroy(g));
      printf("nodes=%d build_us=%.3f first=%.3f reused=%.3f build_and_upload=%.3f uploaded=%.3f\n",
             n, create, first, next, init, ready);
    }
    // The 44 B draft determines verification. The 24 B read depends on that
    // verification, so combining them into one earlier read would be invalid.
    for (int n : {44, 24}) {
      Result r{};
      CU(cuMemcpyDtoH(r.data(), y, n));
      auto t = Clock::now();
      for (int i = 0; i < 33; i++)
        CU(cuMemcpyDtoH(r.data(), y, n));
      printf("d2h=%d us=%.3f\n", n, elapsed(t) / 33);
      if (r[0] != check(1574, src))
        return 6;
    }
  }
  CU(cuMemFreeHost(locked));
  CU(cuMemFree(x));
  CU(cuMemFree(y));
  CU(cuModuleUnload(mod));
  CU(cuStreamDestroy(s));
  CU(cuDevicePrimaryCtxRelease(dev));
}
