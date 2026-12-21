// Standalone device check against the exact serving cubin. No model allocation.
#include <cuda.h>
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(expr) do { CUresult rc = (expr); if(rc != CUDA_SUCCESS) { \
  fprintf(stderr, "CUDA error %d at %d\n", (int)rc, __LINE__); exit(1); } } while(0)
#define LOAD(var, fn) __typeof__(&fn) var = dlsym(lib, #fn); if (!(var)) return 2

static void equal(uint16_t const *data, size_t count, uint16_t expected) {
  for (size_t i = 0; i < count; ++i) {
    if (data[i] != expected) {
      fprintf(stderr, "word %zu = %04x, expected %04x\n", i, data[i], expected);
      exit(1);
    }
  }
}

int main(int argc, char **argv) {
  if (argc != 2) return 2;
  void *lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
  if (!lib) return 2;
  LOAD(init, cuInit);
  LOAD(retain, cuDevicePrimaryCtxRetain);
  LOAD(release, cuDevicePrimaryCtxRelease_v2);
  LOAD(bind_ctx, cuCtxSetCurrent);
  LOAD(load, cuModuleLoad);
  LOAD(unload, cuModuleUnload);
  LOAD(symbol, cuModuleGetFunction);
  LOAD(launch, cuLaunchKernel);
  LOAD(allocate, cuMemAlloc_v2);
  LOAD(drop, cuMemFree_v2);
  LOAD(upload, cuMemcpyHtoD_v2);
  LOAD(download, cuMemcpyDtoH_v2);
  LOAD(fill, cuMemsetD16_v2);
  CHECK(init(0));
  CUcontext context;
  CHECK(retain(&context, 0));
  CHECK(bind_ctx(context));
  CUmodule module;
  CHECK(load(&module, argv[1]));
  // 33 patches hit the second output tile with only one valid row.
  enum { N = 33, D = 1024, H = 5120, ONE = 0x3f80 };
  int grid[] = {154, 42, 11, 3, N, 4, 7};
  CUdeviceptr p, x, y, w, b;
  CHECK(allocate(&p, 12*sizeof(int)));
  CHECK(upload(p, grid, sizeof(grid)));
  CHECK(allocate(&x, N*3072*2));
  CHECK(allocate(&y, N*D*2));
  CHECK(allocate(&w, 588*D*2));
  CHECK(allocate(&b, D*2));
  CHECK(fill(x, ONE, N*588));
  CHECK(fill(w, ONE, D*588));
  CHECK(fill(b, 0, D));
  CUfunction fn;
  uint16_t host[7*H];
  void *patch[] = {&p, &x, &w, &b, &y};
  CHECK(symbol(&fn, module, "vit_patch"));
  CHECK(launch(fn,16,2,1,256,1,1,0,NULL,patch,NULL));
  CHECK(download(host, y, N*D*2));
  equal(host,N*D,0x4413); // 588, including the partial K tile.
  // Constant values under uniform bidirectional attention.
  CHECK(fill(x, 0, N*3072));
  for(int r=0;r<N;r++) CHECK(fill(x+2*(r*3072+2048),ONE,D));
  void *attention[] = {&p,&x,&y};
  CHECK(symbol(&fn, module, "vit_attend"));
  CHECK(launch(fn,16,N,1,256,1,1,0,NULL,attention,NULL));
  CHECK(download(host, y, N*D*2));
  equal(host,N*D,ONE);
  // The last 3x3 field has only two columns. Check channel-major padding.
  void *unfold[] = {&p,&y,&x};
  CHECK(symbol(&fn, module, "vit_unfold"));
  CHECK(launch(fn,1,4,1,256,1,1,0,NULL,unfold,NULL));
  CHECK(download(host, x+3*9216*2, 9216*2));
  for (int j=0;j<9216;j++) equal(host+j,1,j%3==2?0:ONE);
  // Start, four aligned rows, one newline, end.
  CHECK(fill(x, ONE, 4*H));
  CHECK(fill(w, 0x4000, H));
  CHECK(fill(w+2*H, 0x4040, H));
  CHECK(fill(w+4*H, 0x4080, H));
  CUdeviceptr newline=w+2*H, end=w+4*H, out=w+6*H;
  void *pack[] = {&p,&x,&w,&newline,&end,&out};
  CHECK(symbol(&fn, module, "vit_pack"));
  CHECK(launch(fn,1,7,1,256,1,1,0,NULL,pack,NULL));
  CHECK(download(host,out,7*H*2));
  equal(host,H,0x4000);
  equal(host+H,4*H,ONE);
  equal(host+5*H,H,0x4040);
  equal(host+6*H,H,0x4080);
  // Reuse the same scratch for a TP2 batch containing text, image, text.
  // The visual sentinel falls outside the allocated embedding table.
  int meta[] = {1<<20, 0, 0, 0, (1<<20)|129280, 1, 0, 0, (1<<20)|1, 2, 0, 0};
  CHECK(upload(p,meta,sizeof(meta)));
  CHECK(fill(w,ONE,H));
  CHECK(fill(w+2*H,0x4040,H));
  CHECK(fill(y,0,3*H));
  CHECK(fill(y+2*H,0x4000,H));
  void *embed[] = {&p,&w,&x,&b,&y};
  CHECK(symbol(&fn, module, "embed"));
  CHECK(launch(fn,80,3,1,256,1,1,0,NULL,embed,NULL));
  const uint16_t expected[] = {ONE,0x4000,0x4040};
  for (int row=0;row<3;row++) {
    CHECK(download(host,x+row*4*H*2,4*H*2));
    equal(host,4*H,expected[row]);
  }
  // Equal logits. The text bias selects expert 9 and the VL bias selects 17.
  float vl[384] = {0};
  vl[17] = 1;
  CHECK(upload(w,vl,sizeof(vl)));
  CHECK(fill(b,0,384));
  CHECK(fill(b+9*2,0x3c00,1));
  CHECK(fill(x,0,3*384*2));
  CUdeviceptr weights = y+18*sizeof(int);
  void *route[] = {&x,&b,&y,&weights,&w,&p};
  CHECK(symbol(&fn, module, "select6"));
  CHECK(launch(fn,1,3,1,256,1,1,0,NULL,route,NULL));
  int ids[18];
  CHECK(download(ids,y,sizeof(ids)));
  for (int i=0;i<18;i++) {
    int expected_id = i%6 ? i%6-1 : (i==6 ? 17 : 9);
    if (ids[i] != expected_id) {
      fprintf(stderr,"expert %d = %d, expected %d\n",i,ids[i],expected_id);
      return 1;
    }
  }
  CHECK(drop(b)); CHECK(drop(w)); CHECK(drop(y)); CHECK(drop(x)); CHECK(drop(p));
  CHECK(unload(module));
  CHECK(bind_ctx(NULL));
  CHECK(release(0));
  dlclose(lib);
  puts("vision: BF16 patch tail, attention, padding, delimiters, mixed embedding and VL routing passed");
  return 0;
}
