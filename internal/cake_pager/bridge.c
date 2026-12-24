#define _GNU_SOURCE
#include <moonbit.h>
#include <dlfcn.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/random.h>

typedef struct {
  void *so, *volume;
  int (*run)(void *, int, int, int, unsigned char *);
  void (*close)(void *);
} Pager;

MOONBIT_FFI_EXPORT void lf_kv_close(void *handle) {
  Pager *p = handle;
  if (p->volume) p->close(p->volume);
  if (p->so) dlclose(p->so);
  memset(p, 0, sizeof *p);
}

MOONBIT_FFI_EXPORT Pager *lf_kv_open(int pages) {
  Pager *p = moonbit_make_external_object(lf_kv_close, sizeof *p);
  memset(p, 0, sizeof *p);
  const char *path = getenv("LUNACAKE_KV_PROVIDER");
  if (!path || *path != '/') return p;
  p->so = dlopen(path, RTLD_NOW | RTLD_LOCAL);
  if (!p->so) return p;
  void *(*open_volume)(int) = dlsym(p->so, "lc_kv1_open");
  p->run = dlsym(p->so, "lc_kv1_run");
  p->close = dlsym(p->so, "lc_kv1_close");
  if (open_volume && p->run && p->close) p->volume = open_volume(pages);
  return p;
}

MOONBIT_FFI_EXPORT int lf_kv_run(Pager *p, int op, int start, int count, unsigned char *data) {
  if (!p->volume) return -1;
  if (op == 3) return 0;
  if (count <= 0 || (op != 2 && count > (int)(Moonbit_array_length(data) / 65536))) return -1;
  return p->run(p->volume, op, start, count, data);
}

MOONBIT_FFI_EXPORT int lf_kv_ticket(unsigned char *data) {
  if (Moonbit_array_length(data) != 32) return -1;
  return getrandom(data, 32, 0) == 32 ? 0 : -1;
}

MOONBIT_FFI_EXPORT int lf_kv_checkpoint(Pager *p, int op, int id, unsigned char *data) {
  if (!p->volume) return -1;
  if (op == 2) {
    int (*inspect)(void *,int,unsigned char *,int) = dlsym(p->so,"lc_kv3_inspect");
    return inspect ? inspect(p->volume,id,data,(int)Moonbit_array_length(data)) : -1;
  }
  int (*checkpoint)(void *,int,int,unsigned char *,int) = dlsym(p->so, "lc_kv2_checkpoint");
  return checkpoint ? checkpoint(p->volume,op,id,data,(int)Moonbit_array_length(data)) : -1;
}

MOONBIT_FFI_EXPORT uint64_t lf_kv_metric(Pager *p,int kind) {
  if (!p->volume) return 0;
  uint64_t (*metric)(void *,int) = dlsym(p->so,"lc_kv3_metric");
  return metric ? metric(p->volume,kind) : 0;
}

MOONBIT_FFI_EXPORT int lf_kv_drop(int id) {
  const char *path = getenv("LUNACAKE_KV_PROVIDER");
  if (!path || *path != '/') return -1;
  void *so = dlopen(path, RTLD_NOW | RTLD_LOCAL);
  if (!so) return -1;
  int (*drop)(int) = dlsym(so,"lc_kv2_drop");
  int rc = drop ? drop(id) : -1;
  dlclose(so);
  return rc;
}
