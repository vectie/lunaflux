// Host-only CUDA driver probe. Supply frozen cubins, never service pointers.
// verify|time|rotate|prefetch|profile HB used lf:base.cubin [tf:ref.cubin] [lf-shared:alt.cubin ...]
// lf: uses the original 9x160x2 grid. lf-shared: uses the shared-first 9x8x40 grid.
#include "deepseek_moe_probe.cuh"
constexpr int R = 6, Q = 7, N = R * Q, E = 385;
struct Epi {
  P pick, sv0, sv1, sd, xd, y, w, out, ticket;
  int count;
  float clip;
  int act;
};
static_assert(sizeof(Epi) == 88);
template <class T> static P upload(const vector<T> &v) {
  P p = alloc(sizeof(T) * v.size());
  put(p, v);
  return p;
}
struct Side {
  bool tf;
  bool shared_first;
  CUmodule image;
  CUfunction fn;
  P out;
  CUevent begin, end;
  float elapsed = 0;
};
int main(int argc, char **argv) {
  if (argc < 5)
    return 1;
  string mode = argv[1];
  int hb = atoi(argv[2]), used = atoi(argv[3]);
  const bool prefetch = mode == "prefetch";
  if ((mode != "verify" && mode != "time" && mode != "rotate" && mode != "profile" && !prefetch) ||
      (hb != 5 && hb != 6) || used < 6 || used > 36)
    return 1;
  CU(cuInit(0));
  CUdevice dev;
  CUcontext ctx;
  CU(cuDeviceGet(&dev, 0));
  CU(cuDevicePrimaryCtxRetain(&ctx, dev));
  CU(cuCtxSetCurrent(ctx));
  CUstream stream;
  CU(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING));
  // Three hot experts and three rotating experts in the measured shape.
  vector<int> ue(36, -1), ct(36), mem(36 * 8, -1), pick(N), uid(N), members(N * R, -1), counts(E),
      bits(E, hb);
  bits[384] = 10;
  int common = min(3, (36 - used) / 5);
  for (int r = 0; r < R; r++)
    for (int s = 0; s < Q; s++) {
      int job = s == 6
                    ? used
                    : (s < common ? s : common + (r * (6 - common) + s - common) % (used - common));
      int expert = job == used ? 384 : job;
      if (s < 6) {
        ue[job] = expert;
        mem[job * 8 + ct[job]++] = 6 * r + s;
      }
      uid[job] = pick[Q * r + s] = expert;
      members[R * job + counts[expert]++] = 32 * r + s;
    }
  vector<long long> desc(E * 12);
  vector<P> tg(E), tu(E);
  P sv0 = alloc(E * I * 2), sv1 = alloc(E * I * 2), sd = alloc(E * I * 2);
  size_t bytes = 2 * (used * (size_t)H * I * hb / 16 + H * I * 10 / 16) + (used + 1) * 12 * H;
  P base = alloc(bytes);
  size_t off = 0;
  for (int job = 0; job <= used; job++) {
    int e = uid[job];
    for (int j = 0; j < 3; j++) {
      size_t len = j == 2 ? 0 : H * I * bits[e] / 16;
      auto d = desc.data() + 4 * (3 * e + j);
      d[0] = off;
      d[1] = off + len;
      d[2] = off + len + 2 * H;
      d[3] = bits[e];
      vector<unsigned> data(len / 4 + H);
      for (size_t l = 0; l < data.size(); l++)
        data[l] = l < len / 4 ? rnd() : (rnd() & 0x83ff83ffu) | 0x34003400u;
      put(base + off, data);
      if (j < 2)
        (j == 0 ? tg : tu)[e] = base + off;
      P dest = j == 0 ? sv0 : j == 1 ? sv1 : sd;
      CU(cuMemcpyDtoD(dest + e * I * 2, base + d[j == 2 ? 1 : 2], I * 2));
      off += len + 4 * H;
    }
  }
  if (off != bytes)
    return 2;
  vector<_Float16> h(N * 2 * H), g(N * H), u(N * H);
  for (auto &v : h)
    v = (_Float16)(((int)(rnd() >> 16) - 32768) * (1.f / 262144));
  for (int i = 0; i < N * H; i++) {
    int a = i / H * 2 * H + i % H;
    g[i] = (_Float16)(float(h[a]) * 0.08838834764831845f);
    u[i] = (_Float16)(float(h[a + H]) * 0.08838834764831845f);
  }
  P hx = upload(h), mat = upload(desc), ue_d = upload(ue), ct_d = upload(ct), mem_d = upload(mem);
  P dst = alloc(N * 8 * I * 4), dense = alloc(R * 32 * I * 4), pair = alloc(32),
    ticket = alloc(N * 9 * 4);
  P picks = upload(pick), xg = upload(g), xu = upload(u), t0 = upload(tg), t1 = upload(tu);
  P fmt = upload(bits), uids = upload(uid), num = upload(vector<int>{used + 1}),
    mm = upload(members);
  int k = H, n = I, p = N, sk = 4, m = R, q = Q;
  vector<Side> sides;
  for (int i = 4; i < argc; i++) {
    string spec = argv[i];
    auto sep = spec.find(':');
    if (sep == string::npos || sep + 1 == spec.size())
      return 1;
    string kind = spec.substr(0, sep);
    if (kind != "tf" && kind != "lf" && kind != "lf-shared")
      return 1;
    Side a{};
    a.tf = kind == "tf";
    a.shared_first = kind == "lf-shared";
    a.out = alloc(N * I * 2);
    CU(cuModuleLoad(&a.image, argv[i] + sep + 1));
    string sym = a.tf ? "dsv41_x3ld_epi_gu_1_2_10" : "gate_split4_" + to_string(hb);
    CU(cuModuleGetFunction(&a.fn, a.image, sym.c_str()));
    CU(cuEventCreate(&a.begin, 0));
    CU(cuEventCreate(&a.end, 0));
    int regs, sh, local;
    CU(cuFuncGetAttribute(&regs, CU_FUNC_ATTRIBUTE_NUM_REGS, a.fn));
    CU(cuFuncGetAttribute(&sh, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, a.fn));
    CU(cuFuncGetAttribute(&local, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, a.fn));
    printf("%s hb=%d used=%d regs=%d shmem=%d local=%d\n", argv[i], hb, used, regs, sh, local);
    sides.push_back(a);
  }
  // Each rotating layer points at separate physical weights. Only the
  // shapes, scales and routing are shared. Upload is outside timed events.
  vector<array<P, 3>> layers = {{base, t0, t1}};
  if (mode == "rotate" || prefetch)
    for (int i = 1; i < 32; i++) {
      P next = alloc(bytes);
      CU(cuMemcpyDtoD(next, base, bytes));
      vector<P> kg = tg, ku = tu;
      for (int e = 0; e < E; e++)
        if (kg[e]) {
          kg[e] = next + (tg[e] - base);
          ku[e] = next + (tu[e] - base);
        }
      layers.push_back({next, upload(kg), upload(ku)});
    }
  auto launch = [&](Side &a, int layer = 0) {
    auto [base, t0, t1] = layers[layer % layers.size()];
    Epi ep{picks, sv0, sv1, sd, a.out, 0, 0, 0, ticket, E, 10, 1};
    void *tf[] = {&xg,  &xu, &t0, &t1, &fmt, &fmt, &uids, &num, &mm,
                  &dst, &k,  &n,  &p,  &sk,  &m,   &q,    &ep};
    void *lf[] = {&base, &mat, &ue_d, &ct_d, &mem_d, &hx, &dst, &dense, &pair, &ticket, &a.out};
    int gy = a.tf || a.shared_first ? 8 : 160;
    int gz = a.tf ? N : (a.shared_first ? 40 : 2);
    CU(cuLaunchKernel(a.fn, 9, gy, gz, 128, 1, 1, 0, stream, a.tf ? tf : lf, nullptr));
  };
  CU(cuCtxSynchronize());
  for (auto &a : sides) {
    CU(cuMemsetD16Async(a.out, 0x7e00, N * I, stream));
    launch(a);
    CU(cuStreamSynchronize(stream));
    vector<unsigned> tickets(N * 9);
    CU(cuMemcpyDtoH(tickets.data(), ticket, tickets.size() * 4));
    if (count_if(tickets.begin(), tickets.end(), [](auto v) { return v != 0; }))
      return 3;
  }
  if (prefetch) {
    CUmodule extra;
    CUfunction issue;
    CU(cuModuleLoad(&extra, "handoff.cubin"));
    CU(cuModuleGetFunction(&issue, extra, "warm_shared"));
    for (int i = 0; i < 512; i++)
      launch(sides.front());
    CU(cuStreamSynchronize(stream));
    CUevent ticks[3][32];
    for (auto &row : ticks)
      for (auto &ev : row)
        CU(cuEventCreate(&ev, 0));
    for (auto &a : sides) {
      for (int i = 0; i < 32; i++) {
        P w0 = layers[i][0] + (tg[384] - base), w1 = layers[i][0] + (tu[384] - base);
        void *params[] = {&w0, &w1};
        CU(cuEventRecord(ticks[0][i], stream));
        CU(cuLaunchKernel(issue, 2, 1, 1, 32, 1, 1, 0, stream, params, nullptr));
        CU(cuEventRecord(ticks[1][i], stream));
        launch(a, i);
        CU(cuEventRecord(ticks[2][i], stream));
      }
      CU(cuStreamSynchronize(stream));
      float total = 0;
      for (int i = 0; i < 32; i++) {
        a.elapsed += us(ticks[1][i], ticks[2][i]);
        total += us(ticks[0][i], ticks[2][i]);
      }
      printf("prefetch_inclusive_us=%.3f\n", total / 32);
    }
    for (auto &row : ticks)
      for (auto ev : row)
        CU(cuEventDestroy(ev));
    CU(cuModuleUnload(extra));
  }
  // One sample per side. Reverse paired order halfway. Never time replay.
  if (mode == "time" || mode == "rotate") {
    // Exercise the baseline before sampling so an idle device can boost.
    for (int l = 0; l < 512; l++)
      launch(sides.front());
    CU(cuStreamSynchronize(stream));
    for (int pass = 0; pass < 2; pass++) {
      for (size_t j = 0; j < sides.size(); j++) {
        auto &a = sides[pass ? sides.size() - 1 - j : j];
        CU(cuEventRecord(a.begin, stream));
        for (int l = 0; l < 16; l++)
          launch(a, pass * 16 + l);
        CU(cuEventRecord(a.end, stream));
      }
      CU(cuStreamSynchronize(stream));
      for (auto &a : sides)
        a.elapsed += us(a.begin, a.end);
    }
  }
  int fail = 0;
  vector<_Float16> ref(N * I), o(N * I);
  CU(cuMemcpyDtoH(ref.data(), sides.front().out, N * I * 2));
  for (size_t j = 0; j < sides.size(); j++) {
    auto &a = sides[j];
    CU(cuMemcpyDtoH(o.data(), a.out, N * I * 2));
    double xy = 0, xx = 0, yy = 0;
    int diff = 0;
    for (int i = 0; i < N * I; i++) {
      double x = ref[i], y = o[i];
      xy += x * y;
      xx += x * x;
      yy += y * y;
      diff += memcmp(&ref[i], &o[i], 2) != 0;
    }
    double cosine = xy / sqrt(xx * yy);
    printf("%s us=%.3f cos=%.8f norm_ratio=%.6f diff=%d\n", argv[j + 4], a.elapsed / 32, cosine,
           sqrt(yy / xx), diff);
    if (!(cosine > 0.999) ||
        (a.tf && !sides.front().tf && fabs(sqrt(yy / xx) * sqrt(128.) - 1) > 0.002) ||
        (!a.tf && !sides.front().tf && diff))
      fail = 4;
    CU(cuEventDestroy(a.begin));
    CU(cuEventDestroy(a.end));
    CU(cuModuleUnload(a.image));
  }
  for (auto m : pool)
    CU(cuMemFree(m.p));
  CU(cuStreamDestroy(stream));
  CU(cuDevicePrimaryCtxRelease(dev));
  return fail;
}
