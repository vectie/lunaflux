#define _GNU_SOURCE
#include "bridge.c"
#include <assert.h>
#include <stddef.h>

struct object { struct moonbit_object head; unsigned char payload[]; };
void *moonbit_make_external_object(void (*finalize)(void *), uint32_t n) {
  (void)finalize;
  struct object *b = calloc(1,sizeof(*b)+n);
  assert(b);
  b->head.meta = n;
  return b->payload;
}
static void drop(void *p) {
  free((unsigned char *)p - offsetof(struct object,payload));
}
int main(void) {
  unsigned char *data = moonbit_make_external_object(NULL,65536);
  unsigned char *ticket = moonbit_make_external_object(NULL,32);
  assert(lf_kv_ticket(data) && !lf_kv_ticket(ticket));
  Pager *p = lf_kv_open(8);
  assert(!lf_kv_run(p,3,0,0,NULL));
  assert(lf_kv_run(p,1,0,2,data) && lf_kv_run(p,0,0,1,ticket));
  data[65535]=95;
  assert(!lf_kv_run(p,1,0,1,data));
  data[65535]=0;
  assert(!lf_kv_run(p,0,0,1,data) && data[65535]==95);
  if (getenv("LUNACAKE_KV_RUNTIME")) {
    assert(lf_kv_checkpoint(p,1,9,ticket)==32);
    lf_kv_close(p);
    drop(p);
    p = lf_kv_open(8);
    assert(lf_kv_checkpoint(p,2,9,ticket)==32);
    assert(lf_kv_run(p,0,0,1,data));
    assert(lf_kv_checkpoint(p,0,9,ticket)==32);
    assert(lf_kv_metric(p,2)==1 && lf_kv_metric(p,0)>=65536);
    data[65535]=0;
    assert(!lf_kv_run(p,0,0,1,data) && data[65535]==95);
    assert(!lf_kv_drop(9));
  }
  lf_kv_close(p);
  assert(lf_kv_run(p,0,0,1,data));
  lf_kv_close(p);
  drop(p);
  drop(data);
  drop(ticket);
}
