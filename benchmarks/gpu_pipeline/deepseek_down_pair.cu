// Compare the target or draft Down producer with isolated variants. Synthetic TP
// matrices rotate over 32 addresses. There is no network peer in this probe.
// ./down verify|rotate 6 19 opt40.cubin down-active.cubin down-normal.cubin
// ./down verify|rotate 8 15 opt43.cubin opt45.cubin
#include "deepseek_moe_probe.cuh"

template <class T> static P upload(const vector<T> &v) {
  P p = alloc(sizeof(T) * v.size());
  put(p, v);
  return p;
}
struct Side {
  CUmodule mod;
  CUfunction fn;
  CUevent start, stop;
  float elapsed = 0;
};
int main(int argc, char **argv) {
  if (argc < 5) return 1;
  string mode = argv[1];
  int hb = atoi(argv[2]), used = atoi(argv[3]);
  const bool draft = hb == 8;
  const int rows = draft ? 5 : 6, routed = draft ? 3 : 6, shared_bits = draft ? 8 : 10;
  const int jobs = rows * routed;
  if ((mode != "verify" && mode != "rotate") || (hb != 5 && hb != 6 && !draft) ||
      used < routed || used > jobs) return 1;
  CU(cuInit(0));
  CUdevice dev;
  CUcontext ctx;
  CU(cuDeviceGet(&dev, 0));
  CU(cuDevicePrimaryCtxRetain(&ctx, dev));
  CU(cuCtxSetCurrent(ctx));
  CUstream stream;
  CU(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING));
  vector<int> eid(jobs, -1), counts(jobs), slots(jobs * 8, -1);
  int common = min(3, (jobs - used) / (rows - 1));
  for (int r = 0; r < rows; ++r) {
    for (int j = 0; j < routed; ++j) {
      int job = j < common ? j : common + (r * (routed - common) + j - common) % (used - common);
      eid[job] = job;
      // Both kernels encode one row in six slots, even for draft top-3.
      slots[8 * job + counts[job]++] = 6 * r + j;
    }
  }
  vector<long long> table(385 * 12);
  size_t bytes = (size_t(used) * hb + shared_bits) * H * I / 16 + (used + 1) * 4 * H;
  P base = alloc(bytes);
  size_t off = 0;
  for (int j = 0; j <= used; ++j) {
    int e = j == used ? 384 : j;
    int bits = e == 384 ? shared_bits : hb;
    size_t len = H * I * bits / 16;
    auto d = table.data() + e * 12 + 8;
    d[0] = off;
    d[1] = off + len;
    d[2] = d[1] + 2 * H;
    d[3] = bits;
    vector<unsigned> w(len / 4 + H);
    for (size_t i = 0; i < w.size(); ++i)
      w[i] = i < len / 4 ? rnd() : (rnd() & 0x83ff83ffu) | 0x34003400u;
    put(base + off, w);
    off += len + 4 * H;
  }
  if (off != bytes) return 2;
  vector<P> layers{base};
  if (mode == "rotate") {
    while (layers.size() < 32) {
      P p = alloc(bytes);
      CU(cuMemcpyDtoD(p, base, bytes));
      layers.push_back(p);
    }
  }
  vector<_Float16> inputs(rows * 7 * I);
  for (auto &x : inputs) x = (_Float16)((int(rnd() >> 16) - 32768) / 262144.f);
  P mat = upload(table), ue = upload(eid), count = upload(counts), members = upload(slots);
  P hx = upload(inputs), partial = alloc(rows * 7 * H * 2), tmp = alloc(rows * 4 * H * 4);
  P weights = upload(vector<float>(rows * 6, 1.f / routed)), ticket = alloc(40 * 4);
  const size_t size = rows * H * sizeof(float);
  P out = alloc(size), tx;
  void *host;
  CU(cuMemHostAlloc(&host, size, CU_MEMHOSTALLOC_DEVICEMAP));
  CU(cuMemHostGetDevicePointer(&tx, host, 0));
  P link = upload(vector<P>{tx, 0, 0, 0});
  vector<Side> sides(argc - 4);
  string name = "down_fused_hb" + to_string(hb) + (draft ? "_draft" : "");
  for (size_t i = 0; i < sides.size(); ++i) {
    auto &s = sides[i];
    CU(cuModuleLoad(&s.mod, argv[i + 4]));
    CU(cuModuleGetFunction(&s.fn, s.mod, name.c_str()));
    CU(cuEventCreate(&s.start, 0));
    CU(cuEventCreate(&s.stop, 0));
  }
  auto run = [&](Side &s, int layer) {
    void *args[] = {&layers[layer], &mat, &ue, &count, &members, &hx, &partial,
                    &tmp, &weights, &ticket, &out, &link};
    CU(cuLaunchKernel(s.fn, 40, jobs + 4, 1, 128, 1, 1, 0, stream, args, nullptr));
  };
  CU(cuCtxSynchronize());
  int failed = 0;
  vector<float> ref, values(rows * H);
  auto verify = [&]() {
    CU(cuStreamSynchronize(stream));
    CU(cuMemcpyDtoH(values.data(), out, size));
    if (ref.empty()) ref = values;
    if (memcmp(host, values.data(), size) || memcmp(ref.data(), values.data(), size))
      failed = 1;
    for (float v : values) if (!isfinite(v)) failed = 1;
    vector<unsigned> counters(40);
    CU(cuMemcpyDtoH(counters.data(), ticket, 40 * 4));
    for (unsigned c : counters) if (c) failed = 1;
  };
  for (auto &s : sides) {
    memset(host, 0, size);
    CU(cuMemsetD32Async(out, 0x7fc00000, rows * H, stream));
    CU(cuMemsetD16Async(partial, 0x7fc0, rows * 7 * H, stream));
    CU(cuMemsetD32Async(tmp, 0x7fc00000, rows * 4 * H, stream));
    run(s, 0);
    verify();
  }
  if (mode == "rotate" && !failed) {
    for (int i = 0; i < 512; ++i) run(sides.front(), 0);
    CU(cuStreamSynchronize(stream));
    for (int p = 0; p < 2; ++p) {
      for (size_t i = 0; i < sides.size(); ++i) {
        auto &s = sides[p ? sides.size() - i - 1 : i];
        CU(cuEventRecord(s.start, stream));
        for (int j = 0; j < 16; ++j) run(s, p * 16 + j);
        CU(cuEventRecord(s.stop, stream));
        verify();
        s.elapsed += us(s.start, s.stop);
      }
    }
  }
  for (size_t i = 0; i < sides.size(); ++i) {
    auto &s = sides[i];
    printf("%s hb=%d used=%d us=%.3f exact=%d\n", argv[i + 4], hb, used, s.elapsed / 32, !failed);
    CU(cuEventDestroy(s.start));
    CU(cuEventDestroy(s.stop));
    CU(cuModuleUnload(s.mod));
  }
  CU(cuMemFreeHost(host));
  for (auto m : pool) CU(cuMemFree(m.p));
  CU(cuStreamDestroy(stream));
  CU(cuDevicePrimaryCtxRelease(dev));
  return failed;
}
