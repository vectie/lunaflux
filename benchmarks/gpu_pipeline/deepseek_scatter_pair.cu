// Host-only CUDA driver check for paired decode. Compare the fused residual
// path against two kernel launches on the same synthetic, nonuniform data.
// Usage: ./scatter old.cubin new.cubin
#include "deepseek_moe_probe.cuh"

static float sample() { return (int(rnd() >> 16) - 32768) / 65536.f; }
static uint16_t bf(float u) {
  uint32_t w;
  memcpy(&w, &u, 4);
  return uint16_t(w >> 16);
}
static float fp(uint16_t v) {
  uint32_t w = uint32_t(v) << 16;
  float f;
  memcpy(&f, &w, 4);
  return f;
}
static void launch(CUmodule mod, string name, int x, int r, int block, vector<P> args) {
  CUfunction fn;
  CU(cuModuleGetFunction(&fn, mod, name.c_str()));
  vector<void *> params;
  for (auto &a : args) params.push_back(&a);
  CU(cuLaunchKernel(fn, x, r, 1, block, 1, 1, 0, nullptr, params.data(), nullptr));
}
// Reuse the scratch after L2 discard. Only the 25 result values per row
// and the reset ticket are observable after the final CTA.
static bool check_mix(CUmodule old, CUmodule next) {
  vector<uint16_t> x(6 * 4 * H), fn(24 * 4 * H);
  vector<float> base(24), scale{0.5f, 0.75f, 1.f}, ref(150), out(150);
  for (auto &v : fn) v = bf(sample());
  for (auto &v : base) v = sample();
  P input = alloc(x.size() * 2), weights = alloc(fn.size() * 2);
  P bias = alloc(96), scales = alloc(12), partial = alloc(160 * 6 * 32 * 4);
  P ticket = alloc(4), result = alloc(150 * 4);
  put(weights, fn);
  put(bias, base);
  put(scales, scale);
  for (int i = 0; i < 2; ++i) {
    for (auto &v : x) v = bf(sample());
    put(input, x);
    for (auto mod : {old, next}) {
      CU(cuMemsetD32(result, 0x7fc00000, 150));
      launch(mod, "lf_overlap_mix", 160, 1, 192,
             {input, weights, bias, scales, partial, ticket, result});
      unsigned count;
      CU(cuMemcpyDtoH(out.data(), result, 150 * 4));
      CU(cuMemcpyDtoH(&count, ticket, 4));
      if (count || !all_of(out.begin(), out.end(), [](float v) { return isfinite(v); }))
        return false;
      if (mod == old) ref = out;
      else if (memcmp(ref.data(), out.data(), 150 * 4)) return false;
    }
  }
  return true;
}
int main(int argc, char **argv) {
  if (argc != 3) return 1;
  CU(cuInit(0));
  CUdevice dev;
  CUcontext ctx;
  CU(cuDeviceGet(&dev, 0));
  CU(cuDevicePrimaryCtxRetain(&ctx, dev));
  CU(cuCtxSetCurrent(ctx));
  CUmodule old, next;
  CU(cuModuleLoad(&old, argv[1]));
  CU(cuModuleLoad(&next, argv[2]));
  P sv = alloc(2 * H), matrix = alloc(32), norm = alloc(2 * H);
  put(matrix, vector<int64_t>{0, 0, 0, 10});
  CU(cuMemsetD16(sv, 0x3c00, H));
  vector<uint16_t> n(H);
  for (auto &v : n) v = bf(1.f + sample());
  put(norm, n);
  int failed = 0;
  for (int r : {6, 5, 3, 1}) {
    int len = r * H;
    P peer = alloc(4 * len), received = alloc(8), local = alloc(4 * len);
    P x = alloc(8 * len), mix = alloc(100 * r), y = alloc(2 * len);
    P rms = alloc(40 * 4 * r), ticket = alloc(4 * r);
    put(received, vector<P>{peer});
    vector<float> a(len), b(len), p(25 * r);
    vector<uint16_t> initial(4 * len), xr(4 * len), yr(len), out(4 * len), yn(len);
    for (auto &u : a) u = sample();
    for (auto &u : b) u = sample();
    for (auto &u : p) u = sample();
    for (auto &u : initial) u = bf(sample());
    put(peer, a);
    put(local, b);
    put(mix, p);
    for (int finish : {0, 1}) {
      string op = finish ? "tp_sum_dec_finish_scatter" : "tp_sum_dec_scatter";
      vector<P> args;
      if (finish) args = {sv, matrix};
      args.insert(args.end(), {received, local, x, mix});
      put(x, initial);
      launch(old, op, finish ? 40 : 20, r, finish ? 128 : 256, args);
      launch(old, "collapse", 1, r, 256, {x, mix, norm, y});
      CU(cuMemcpyDtoH(xr.data(), x, 8 * len));
      CU(cuMemcpyDtoH(yr.data(), y, 2 * len));
      launch(next, "collapse", 1, r, 256, {x, mix, norm, y});
      CU(cuMemcpyDtoH(yn.data(), y, 2 * len));
      bool standalone = yn == yr;
      put(x, initial);
      CU(cuMemsetD16(y, 0x7fc0, len));
      args.insert(args.end(), {norm, y, rms, ticket});
      launch(next, op + "_collapse", finish ? 40 : 20, r, finish ? 128 : 256, args);
      CU(cuMemcpyDtoH(out.data(), x, 8 * len));
      CU(cuMemcpyDtoH(yn.data(), y, 2 * len));
      vector<unsigned> tickets(r);
      CU(cuMemcpyDtoH(tickets.data(), ticket, r * 4));
      bool reset = tickets == vector<unsigned>(r);
      double error = 0, ref = 0;
      int diff = 0;
      for (int i = 0; i < len; ++i) {
        double u = fp(yr[i]), v = fp(yn[i]);
        error += (u - v) * (u - v);
        ref += u * u;
        diff += yn[i] != yr[i];
      }
      double rel = sqrt(error / ref);
      printf("%s rows=%d x_equal=%d standalone_equal=%d ticket_reset=%d y_diff=%d/%d rel_l2=%.9g\n",
             op.c_str(), r, xr == out, standalone, reset, diff, len, rel);
      if (!standalone || xr != out || !reset || !(rel < 0.001)) failed = 1;
    }
  }
  bool mix_equal = check_mix(old, next);
  printf("lf_overlap_mix_equal=%d\n", mix_equal);
  if (!mix_equal) failed = 1;
  for (auto m : pool) CU(cuMemFree(m.p));
  CU(cuModuleUnload(next));
  CU(cuModuleUnload(old));
  CU(cuDevicePrimaryCtxRelease(dev));
  return failed;
}
