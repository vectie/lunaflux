#define _POSIX_C_SOURCE 200809L
#include "nccl_abi.h"

#if defined(__linux__)
#include "roce_kernel_ptx.h"

#include <arpa/inet.h>
#include <dlfcn.h>
#include <infiniband/verbs.h>
#include <pthread.h>
#include <sched.h>
#include <time.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define LF_ROCE_MAX_BYTES (16 * 1024 * 1024)
#define LF_ROCE_RECV_POSTS 16
#define LF_CU_MEMHOSTALLOC_DEVICEMAP 0x02U

typedef int (*lf_cu_mem_host_alloc_fn)(void **, size_t, unsigned int);
typedef int (*lf_cu_mem_free_host_fn)(void *);
typedef int (*lf_cu_mem_host_get_dev_ptr_fn)(uintptr_t *, void *, unsigned int);
typedef int (*lf_cu_mem_alloc_fn)(uintptr_t *, size_t);
typedef int (*lf_cu_mem_free_fn)(uintptr_t);
typedef int (*lf_cu_memcpy_htod_async_fn)(uintptr_t, const void *, size_t, void *);
typedef int (*lf_cu_memcpy_dtoh_async_fn)(void *, uintptr_t, size_t, void *);
typedef int (*lf_cu_stream_create_fn)(void **, unsigned int);
typedef int (*lf_cu_stream_destroy_fn)(void *);
typedef int (*lf_cu_stream_sync_fn)(void *);
typedef int (*lf_cu_module_load_data_fn)(void **, const void *);
typedef int (*lf_cu_module_unload_fn)(void *);
typedef int (*lf_cu_module_get_func_fn)(void **, void *, const char *);
typedef int (*lf_cu_launch_kernel_fn)(
  void *, unsigned int, unsigned int, unsigned int,
  unsigned int, unsigned int, unsigned int,
  unsigned int, void *, void **, void **
);

typedef struct {
  struct ibv_device **(*get_device_list)(int *);
  void (*free_device_list)(struct ibv_device **);
  const char *(*get_device_name)(struct ibv_device *);
  struct ibv_context *(*open_device)(struct ibv_device *);
  int (*close_device)(struct ibv_context *);
  struct ibv_pd *(*alloc_pd)(struct ibv_context *);
  int (*dealloc_pd)(struct ibv_pd *);
  struct ibv_cq *(*create_cq)(struct ibv_context *, int, void *, struct ibv_comp_channel *, int);
  int (*destroy_cq)(struct ibv_cq *);
  struct ibv_qp *(*create_qp)(struct ibv_pd *, struct ibv_qp_init_attr *);
  int (*destroy_qp)(struct ibv_qp *);
  int (*modify_qp)(struct ibv_qp *, struct ibv_qp_attr *, int);
  struct ibv_mr *(*reg_mr_iova2)(struct ibv_pd *, void *, size_t, uint64_t, unsigned int);
  struct ibv_mr *(*reg_mr)(struct ibv_pd *, void *, size_t, int);
  int (*dereg_mr)(struct ibv_mr *);
  int (*query_port)(struct ibv_context *, uint8_t, struct ibv_port_attr *);
  int (*query_gid)(struct ibv_context *, uint8_t, int, union ibv_gid *);
} lf_ibv_api;

typedef struct {
  uint32_t qpn;
  uint32_t psn;
  uint32_t rkey;
  uint32_t gid_index;
  uint64_t remote_addr;
  uint8_t gid[16];
  uint32_t active_mtu;
  uint8_t pad[20];
} lf_roce_handshake;

_Static_assert(sizeof(lf_roce_handshake) == 64, "roce handshake size");

typedef struct {
  atomic_uint req_seq;   /* offset 0: written by GPU after send_buf ready */
  uint32_t req_bytes;    /* offset 4: written by GPU before req_seq */
  atomic_uint ack_seq;   /* offset 8: written by CPU proxy after RDMA recv */
  atomic_uint stop;      /* offset 12: written by destroy() */
  uint32_t gpu_seq;      /* offset 16: monotonic counter owned by GPU */
  uint32_t pad[11];
} lf_roce_doorbell;

_Static_assert(sizeof(lf_roce_doorbell) == 64, "roce doorbell size");

struct lf_roce_tp2 {
  void *ibv_lib;
  void *cuda_lib;
  lf_ibv_api ibv;
  lf_cu_mem_host_alloc_fn cu_mem_host_alloc;
  lf_cu_mem_free_host_fn cu_mem_free_host;
  lf_cu_mem_host_get_dev_ptr_fn cu_host_get_dev_ptr;
  lf_cu_module_load_data_fn cu_module_load_data;
  lf_cu_module_unload_fn cu_module_unload;
  lf_cu_module_get_func_fn cu_module_get_func;
  lf_cu_launch_kernel_fn cu_launch_kernel;
  void *cu_mod;
  void *cu_fn;
  struct ibv_context *ctx;
  struct ibv_pd *pd;
  struct ibv_cq *cq;
  struct ibv_qp *qp;
  struct ibv_mr *send_mr;
  struct ibv_mr *recv_mr;
  void *send_buf;
  void *recv_buf;
  lf_roce_doorbell *doorbell;
  uintptr_t d_send_buf;
  uintptr_t d_recv_buf;
  uintptr_t d_doorbell;
  uint64_t remote_addr;
  uint32_t remote_rkey;
  pthread_t proxy_thread;
  int proxy_started;
  int direct;
  uint32_t max_inline;
  lf_roce_handshake local;
  atomic_int failed;
};

static int lf_roce_pick_gid(const char *hca) {
  const char *env_gid = getenv("NCCL_IB_GID_INDEX");
  if (env_gid != NULL && env_gid[0] != '\0') {
    int idx = atoi(env_gid);
    if (idx >= 0 && idx < 16) return idx;
  }
  for (int i = 0; i < 16; ++i) {
    char tpath[256], gpath[256], tbuf[64], gbuf[128];
    snprintf(tpath, sizeof(tpath), "/sys/class/infiniband/%s/ports/1/gid_attrs/types/%d", hca, i);
    snprintf(gpath, sizeof(gpath), "/sys/class/infiniband/%s/ports/1/gids/%d", hca, i);
    FILE *ft = fopen(tpath, "r");
    FILE *fg = fopen(gpath, "r");
    int ok = 0;
    if (ft && fg && fgets(tbuf, sizeof(tbuf), ft) && fgets(gbuf, sizeof(gbuf), fg)) {
      if (strstr(tbuf, "RoCE v2") != NULL && strstr(gbuf, "0000:ffff:") != NULL) {
        ok = 1;
      }
    }
    if (ft) fclose(ft);
    if (fg) fclose(fg);
    if (ok) return i;
  }
  return 3;
}

static int lf_roce_post_one_recv(struct lf_roce_tp2 *r) {
  struct ibv_recv_wr wr;
  struct ibv_recv_wr *bad = NULL;
  memset(&wr, 0, sizeof(wr));
  wr.wr_id = 0x52454356ULL;
  return ibv_post_recv(r->qp, &wr, &bad);
}

static void *lf_roce_proxy_main(void *arg) {
  struct lf_roce_tp2 *r = (struct lf_roce_tp2 *)arg;
  lf_roce_doorbell *db = r->doorbell;
  uint32_t last_seq = 0, early_bytes = 0;
  uint32_t idle_spins = 0;
  while (atomic_load_explicit(&db->stop, memory_order_acquire) == 0) {
    uint32_t seq = atomic_load_explicit(&db->req_seq, memory_order_acquire);
    if (seq == last_seq) {
      if (++idle_spins > 5000000U) {
        struct timespec ts = {0, 100000};
        nanosleep(&ts, NULL);
        idle_spins = 5000000U;
      }
      continue;
    }
    idle_spins = 0;
    uint32_t bytes = db->req_bytes;

    if (!bytes || bytes > LF_ROCE_MAX_BYTES / (1U + (unsigned)r->direct) ||
        (early_bytes && early_bytes != bytes)) {
      atomic_store(&db->stop, 1);
      return NULL;
    }
    struct ibv_sge sge;
    sge.addr = (uintptr_t)r->send_buf;
    sge.length = bytes;
    sge.lkey = r->send_mr->lkey;

    struct ibv_send_wr wr;
    struct ibv_send_wr *bad = NULL;
    memset(&wr, 0, sizeof(wr));
    wr.wr_id = (uint64_t)seq;
    wr.sg_list = &sge;
    wr.num_sge = 1;
    wr.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
    wr.send_flags = IBV_SEND_SIGNALED | (bytes <= r->max_inline ? IBV_SEND_INLINE : 0);
    wr.imm_data = htonl(seq);
    /* The faster peer can post the next write while this GPU still reads
       the current response. Alternate receive slots on the direct path. */
    wr.wr.rdma.remote_addr = r->remote_addr +
      (r->direct && (seq & 1) ? LF_ROCE_MAX_BYTES / 2 : 0);
    wr.wr.rdma.rkey = r->remote_rkey;

    if (ibv_post_send(r->qp, &wr, &bad) != 0) {
      if (r->direct) atomic_store(&db->stop, 1);
      atomic_store(&r->failed, 1);
      atomic_store_explicit(&db->ack_seq, seq, memory_order_release);
      break;
    }

    int got_send = 0;
    int got_recv = early_bytes != 0;
    early_bytes = 0;
    while (!got_send || !got_recv) {
      if (atomic_load_explicit(&db->stop, memory_order_acquire) != 0) {
        atomic_store_explicit(&db->ack_seq, seq, memory_order_release);
        return NULL;
      }
      struct ibv_wc wc[4];
      int n = ibv_poll_cq(r->cq, 4, wc);
      if (n < 0) {
        if (r->direct) atomic_store(&db->stop, 1);
        atomic_store(&r->failed, 1);
        atomic_store_explicit(&db->ack_seq, seq, memory_order_release);
        return NULL;
      }
      for (int i = 0; i < n; ++i) {
        if (wc[i].status != IBV_WC_SUCCESS) {
          if (r->direct) {
            fprintf(stderr, "RoCE completion failed status=%d sequence=%u\n", wc[i].status, seq);
            atomic_store(&db->stop, 1);
          }
          atomic_store(&r->failed, 1);
          atomic_store_explicit(&db->ack_seq, seq, memory_order_release);
          return NULL;
        }
        if (wc[i].opcode == IBV_WC_RDMA_WRITE) {
          got_send = 1;
        } else if (wc[i].opcode == IBV_WC_RECV_RDMA_WITH_IMM) {
          uint32_t tag = ntohl(wc[i].imm_data);
          if (tag == seq && !got_recv && wc[i].byte_len == bytes) got_recv = 1;
          else if (tag == seq + 1 && got_recv && !early_bytes) early_bytes = wc[i].byte_len;
          else {
            atomic_store(&db->stop, 1);
            atomic_store(&r->failed, 1);
            atomic_store(&db->ack_seq, seq);
            return NULL;
          }
          if (lf_roce_post_one_recv(r) != 0) {
            if (r->direct) atomic_store(&db->stop, 1);
            atomic_store(&r->failed, 1);
            atomic_store_explicit(&db->ack_seq, seq, memory_order_release);
            return NULL;
          }
        }
      }
    }

    last_seq = seq;
    atomic_store_explicit(&db->ack_seq, seq, memory_order_release);
  }
  return NULL;
}

void lf_roce_tp2_destroy(struct lf_roce_tp2 *r) {
  if (r == NULL) return;
  if (r->proxy_started && r->doorbell != NULL) {
    atomic_store_explicit(&r->doorbell->stop, 1, memory_order_release);
    pthread_join(r->proxy_thread, NULL);
    r->proxy_started = 0;
  }
  if (r->cu_mod && r->cu_module_unload) r->cu_module_unload(r->cu_mod);
  if (r->qp) r->ibv.destroy_qp(r->qp);
  if (r->cq) r->ibv.destroy_cq(r->cq);
  if (r->send_mr) r->ibv.dereg_mr(r->send_mr);
  if (r->recv_mr) r->ibv.dereg_mr(r->recv_mr);
  if (r->doorbell && r->cu_mem_free_host) r->cu_mem_free_host(r->doorbell);
  if (r->send_buf && r->cu_mem_free_host) r->cu_mem_free_host(r->send_buf);
  if (r->recv_buf && r->cu_mem_free_host) r->cu_mem_free_host(r->recv_buf);
  if (r->pd) r->ibv.dealloc_pd(r->pd);
  if (r->ctx) r->ibv.close_device(r->ctx);
  if (r->ibv_lib) dlclose(r->ibv_lib);
  if (r->cuda_lib) dlclose(r->cuda_lib);
  free(r);
}

static struct lf_roce_tp2 *lf_roce_connect(struct lf_roce_tp2 *, const lf_roce_handshake *);

static struct lf_roce_tp2 *lf_roce_prepare(lf_nccl_communicator *c, uint8_t *hello) {
  if (!hello && (c == NULL || c->world_size != 2 || c->api == NULL || c->api->library == NULL)) return NULL;
  const char *disable = getenv("LF_ROCE_DISABLE");
  if (disable != NULL && disable[0] == '1') return NULL;
  const char *hca_env = getenv("NCCL_IB_HCA");
  if (hca_env == NULL || hca_env[0] == '\0') return NULL;
  /* Support both single-rail ("rocep1s0f1") and dual-rail comma-separated
   * ("rocep1s0f0,rocep1s0f1") ConnectX-7 HCA specifications. */
  char hca_buf[64];
  size_t hca_len = 0;
  while (hca_env[hca_len] != '\0' && hca_env[hca_len] != ',' && hca_len + 1 < sizeof(hca_buf)) {
    hca_buf[hca_len] = hca_env[hca_len];
    hca_len++;
  }
  hca_buf[hca_len] = '\0';
  const char *hca = hca_buf;

  struct lf_roce_tp2 *r = (struct lf_roce_tp2 *)calloc(1, sizeof(*r));
  if (r == NULL) return NULL;
  atomic_init(&r->failed, 0);

  r->ibv_lib = dlopen("libibverbs.so.1", RTLD_NOW | RTLD_LOCAL);
  r->cuda_lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
  if (!r->ibv_lib || !r->cuda_lib) { lf_roce_tp2_destroy(r); return NULL; }

  #define LOAD_SYM(lib, dst, name) do { *(void **)(&(dst)) = dlsym((lib), (name)); if (!(dst)) { lf_roce_tp2_destroy(r); return NULL; } } while (0)
  LOAD_SYM(r->ibv_lib, r->ibv.get_device_list, "ibv_get_device_list");
  LOAD_SYM(r->ibv_lib, r->ibv.free_device_list, "ibv_free_device_list");
  LOAD_SYM(r->ibv_lib, r->ibv.get_device_name, "ibv_get_device_name");
  LOAD_SYM(r->ibv_lib, r->ibv.open_device, "ibv_open_device");
  LOAD_SYM(r->ibv_lib, r->ibv.close_device, "ibv_close_device");
  LOAD_SYM(r->ibv_lib, r->ibv.alloc_pd, "ibv_alloc_pd");
  LOAD_SYM(r->ibv_lib, r->ibv.dealloc_pd, "ibv_dealloc_pd");
  LOAD_SYM(r->ibv_lib, r->ibv.create_cq, "ibv_create_cq");
  LOAD_SYM(r->ibv_lib, r->ibv.destroy_cq, "ibv_destroy_cq");
  LOAD_SYM(r->ibv_lib, r->ibv.create_qp, "ibv_create_qp");
  LOAD_SYM(r->ibv_lib, r->ibv.destroy_qp, "ibv_destroy_qp");
  LOAD_SYM(r->ibv_lib, r->ibv.modify_qp, "ibv_modify_qp");
  LOAD_SYM(r->ibv_lib, r->ibv.dereg_mr, "ibv_dereg_mr");
  LOAD_SYM(r->ibv_lib, r->ibv.query_port, "ibv_query_port");
  LOAD_SYM(r->ibv_lib, r->ibv.query_gid, "ibv_query_gid");
  *(void **)(&r->ibv.reg_mr_iova2) = dlsym(r->ibv_lib, "ibv_reg_mr_iova2");
  *(void **)(&r->ibv.reg_mr) = dlsym(r->ibv_lib, "ibv_reg_mr");
  if (!r->ibv.reg_mr_iova2 && !r->ibv.reg_mr) { lf_roce_tp2_destroy(r); return NULL; }

  LOAD_SYM(r->cuda_lib, r->cu_mem_host_alloc, "cuMemHostAlloc");
  LOAD_SYM(r->cuda_lib, r->cu_mem_free_host, "cuMemFreeHost");
  LOAD_SYM(r->cuda_lib, r->cu_host_get_dev_ptr, "cuMemHostGetDevicePointer_v2");
  LOAD_SYM(r->cuda_lib, r->cu_module_load_data, "cuModuleLoadData");
  LOAD_SYM(r->cuda_lib, r->cu_module_unload, "cuModuleUnload");
  LOAD_SYM(r->cuda_lib, r->cu_module_get_func, "cuModuleGetFunction");
  LOAD_SYM(r->cuda_lib, r->cu_launch_kernel, "cuLaunchKernel");

  lf_cu_mem_alloc_fn cu_alloc = NULL;
  lf_cu_mem_free_fn cu_free = NULL;
  lf_cu_memcpy_htod_async_fn cu_htod = NULL;
  lf_cu_memcpy_dtoh_async_fn cu_dtoh = NULL;
  lf_cu_stream_create_fn cu_stream_create = NULL;
  lf_cu_stream_destroy_fn cu_stream_destroy = NULL;
  lf_cu_stream_sync_fn cu_stream_sync = NULL;
  LOAD_SYM(r->cuda_lib, cu_alloc, "cuMemAlloc_v2");
  LOAD_SYM(r->cuda_lib, cu_free, "cuMemFree_v2");
  LOAD_SYM(r->cuda_lib, cu_htod, "cuMemcpyHtoDAsync_v2");
  LOAD_SYM(r->cuda_lib, cu_dtoh, "cuMemcpyDtoHAsync_v2");
  LOAD_SYM(r->cuda_lib, cu_stream_create, "cuStreamCreate");
  LOAD_SYM(r->cuda_lib, cu_stream_destroy, "cuStreamDestroy_v2");
  LOAD_SYM(r->cuda_lib, cu_stream_sync, "cuStreamSynchronize");
  #undef LOAD_SYM

  if (!hello && (r->cu_module_load_data(&r->cu_mod, LF_ROCE_ALLREDUCE_PTX) != 0 ||
      r->cu_module_get_func(&r->cu_fn, r->cu_mod, "lf_roce_allreduce_f32") != 0)) {
    lf_roce_tp2_destroy(r);
    return NULL;
  }

  int num_devs = 0;
  struct ibv_device **list = r->ibv.get_device_list(&num_devs);
  if (!list) { lf_roce_tp2_destroy(r); return NULL; }
  struct ibv_device *chosen = NULL;
  for (int i = 0; i < num_devs; ++i) {
    if (strcmp(r->ibv.get_device_name(list[i]), hca) == 0) {
      chosen = list[i];
      break;
    }
  }
  if (!chosen) { r->ibv.free_device_list(list); lf_roce_tp2_destroy(r); return NULL; }
  r->ctx = r->ibv.open_device(chosen);
  r->ibv.free_device_list(list);
  if (!r->ctx) { lf_roce_tp2_destroy(r); return NULL; }

  r->pd = r->ibv.alloc_pd(r->ctx);
  r->cq = r->ibv.create_cq(r->ctx, 64, NULL, NULL, 0);
  if (!r->pd || !r->cq) { lf_roce_tp2_destroy(r); return NULL; }

  void *db_raw = NULL;
  if (r->cu_mem_host_alloc(&r->send_buf, LF_ROCE_MAX_BYTES, LF_CU_MEMHOSTALLOC_DEVICEMAP) != 0 ||
      r->cu_mem_host_alloc(&r->recv_buf, LF_ROCE_MAX_BYTES, LF_CU_MEMHOSTALLOC_DEVICEMAP) != 0 ||
      r->cu_mem_host_alloc(&db_raw, sizeof(lf_roce_doorbell), LF_CU_MEMHOSTALLOC_DEVICEMAP) != 0) {
    lf_roce_tp2_destroy(r);
    return NULL;
  }
  r->doorbell = (lf_roce_doorbell *)db_raw;
  memset(r->doorbell, 0, sizeof(lf_roce_doorbell));
  if (r->cu_host_get_dev_ptr(&r->d_send_buf, r->send_buf, 0) != 0 ||
      r->cu_host_get_dev_ptr(&r->d_recv_buf, r->recv_buf, 0) != 0 ||
      r->cu_host_get_dev_ptr(&r->d_doorbell, r->doorbell, 0) != 0) {
    lf_roce_tp2_destroy(r);
    return NULL;
  }

  int access = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE;
  r->send_mr = r->ibv.reg_mr_iova2
    ? r->ibv.reg_mr_iova2(r->pd, r->send_buf, LF_ROCE_MAX_BYTES, (uintptr_t)r->send_buf, (unsigned int)access)
    : r->ibv.reg_mr(r->pd, r->send_buf, LF_ROCE_MAX_BYTES, access);
  r->recv_mr = r->ibv.reg_mr_iova2
    ? r->ibv.reg_mr_iova2(r->pd, r->recv_buf, LF_ROCE_MAX_BYTES, (uintptr_t)r->recv_buf, (unsigned int)access)
    : r->ibv.reg_mr(r->pd, r->recv_buf, LF_ROCE_MAX_BYTES, access);
  if (!r->send_mr || !r->recv_mr) { lf_roce_tp2_destroy(r); return NULL; }

  struct ibv_qp_init_attr qia;
  memset(&qia, 0, sizeof(qia));
  qia.send_cq = r->cq;
  qia.recv_cq = r->cq;
  qia.qp_type = IBV_QPT_RC;
  qia.cap.max_send_wr = 32;
  qia.cap.max_recv_wr = 32;
  qia.cap.max_send_sge = 1;
  qia.cap.max_recv_sge = 1;
  qia.cap.max_inline_data = 64;
  r->qp = r->ibv.create_qp(r->pd, &qia);
  if (!r->qp) {
    qia.cap.max_inline_data = 0;
    r->qp = r->ibv.create_qp(r->pd, &qia);
  }
  if (!r->qp) { lf_roce_tp2_destroy(r); return NULL; }
  r->max_inline = qia.cap.max_inline_data;

  struct ibv_qp_attr attr;
  memset(&attr, 0, sizeof(attr));
  attr.qp_state = IBV_QPS_INIT;
  attr.pkey_index = 0;
  attr.port_num = 1;
  attr.qp_access_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE;
  if (r->ibv.modify_qp(r->qp, &attr, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) != 0) {
    lf_roce_tp2_destroy(r);
    return NULL;
  }

  int gid_idx = lf_roce_pick_gid(hca);
  union ibv_gid local_gid;
  memset(&local_gid, 0, sizeof(local_gid));
  if (r->ibv.query_gid(r->ctx, 1, gid_idx, &local_gid) != 0) {
    lf_roce_tp2_destroy(r);
    return NULL;
  }

  lf_roce_handshake local_hs, peer_hs[2];
  memset(&local_hs, 0, sizeof(local_hs));
  struct ibv_port_attr port = {0};
  if (r->ibv.query_port(r->ctx, 1, &port) != 0 || port.state != IBV_PORT_ACTIVE ||
      port.active_mtu < IBV_MTU_256 || port.active_mtu > IBV_MTU_4096) {
    lf_roce_tp2_destroy(r);
    return NULL;
  }
  local_hs.active_mtu = port.active_mtu;
  local_hs.qpn = r->qp->qp_num;
  local_hs.psn = 0x123456U;
  local_hs.rkey = r->recv_mr->rkey;
  local_hs.gid_index = (uint32_t)gid_idx;
  local_hs.remote_addr = (uintptr_t)r->recv_buf;
  memcpy(local_hs.gid, local_gid.raw, 16);

  r->local = local_hs;
  if (hello) {
    _Static_assert(sizeof(local_hs) <= 64, "TP hello length");
    memcpy(hello, &local_hs, sizeof(local_hs));
    r->direct = 1;
    return r;
  }
  uintptr_t d_send = 0, d_recv = 0;
  void *tmp_stream = NULL;
  if (cu_alloc(&d_send, sizeof(local_hs)) != 0 ||
      cu_alloc(&d_recv, sizeof(peer_hs)) != 0 ||
      cu_stream_create(&tmp_stream, 0) != 0) {
    if (d_send) cu_free(d_send);
    if (d_recv) cu_free(d_recv);
    if (tmp_stream) cu_stream_destroy(tmp_stream);
    lf_roce_tp2_destroy(r);
    return NULL;
  }
  memcpy(r->send_buf, &local_hs, sizeof(local_hs));
  cu_htod(d_send, r->send_buf, sizeof(local_hs), tmp_stream);
  lf_nccl_result nr = c->api->all_gather(
    (const void *)d_send, (void *)d_recv, sizeof(local_hs), 0 /* ncclInt8 */, c->handle, tmp_stream
  );
  if (nr == 0 || nr == LF_NCCL_IN_PROGRESS) {
    cu_dtoh(r->recv_buf, d_recv, sizeof(peer_hs), tmp_stream);
    cu_stream_sync(tmp_stream);
    memcpy(peer_hs, r->recv_buf, sizeof(peer_hs));
  }
  cu_free(d_send);
  cu_free(d_recv);
  cu_stream_destroy(tmp_stream);
  if (nr != 0 && nr != LF_NCCL_IN_PROGRESS) {
    lf_roce_tp2_destroy(r);
    return NULL;
  }

  return lf_roce_connect(r, &peer_hs[1 - c->rank]);
}

struct lf_roce_tp2 *lf_roce_tp2_try_init(lf_nccl_communicator *c) {
  return lf_roce_prepare(c, NULL);
}

static struct lf_roce_tp2 *lf_roce_connect(struct lf_roce_tp2 *r, const lf_roce_handshake *remote) {
  struct ibv_qp_attr attr;
  int gid_idx = (int)r->local.gid_index;
  lf_roce_handshake local_hs = r->local;
  r->remote_addr = remote->remote_addr;
  r->remote_rkey = remote->rkey;

  memset(&attr, 0, sizeof(attr));
  attr.qp_state = IBV_QPS_RTR;
  /* max_mtu is a capability, not the negotiated Ethernet path. */
  if (remote->active_mtu < IBV_MTU_256 || remote->active_mtu > IBV_MTU_4096) {
    lf_roce_tp2_destroy(r);
    return NULL;
  }
  attr.path_mtu = (enum ibv_mtu)(local_hs.active_mtu < remote->active_mtu ?
    local_hs.active_mtu : remote->active_mtu);
  attr.dest_qp_num = remote->qpn;
  attr.rq_psn = remote->psn;
  attr.max_dest_rd_atomic = 1;
  attr.min_rnr_timer = 12;
  attr.ah_attr.is_global = 1;
  attr.ah_attr.port_num = 1;
  attr.ah_attr.grh.sgid_index = (uint8_t)gid_idx;
  attr.ah_attr.grh.hop_limit = 64;
  memcpy(attr.ah_attr.grh.dgid.raw, remote->gid, 16);
  if (r->ibv.modify_qp(
        r->qp, &attr,
        IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
          IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER) != 0) {
    lf_roce_tp2_destroy(r);
    return NULL;
  }

  memset(&attr, 0, sizeof(attr));
  attr.qp_state = IBV_QPS_RTS;
  attr.timeout = 14;
  attr.retry_cnt = 7;
  attr.rnr_retry = 7;
  attr.sq_psn = local_hs.psn;
  attr.max_rd_atomic = 1;
  if (r->ibv.modify_qp(
        r->qp, &attr,
        IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY |
          IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC) != 0) {
    lf_roce_tp2_destroy(r);
    return NULL;
  }

  for (int i = 0; i < LF_ROCE_RECV_POSTS; ++i) {
    if (lf_roce_post_one_recv(r) != 0) {
      lf_roce_tp2_destroy(r);
      return NULL;
    }
  }

  if (pthread_create(&r->proxy_thread, NULL, lf_roce_proxy_main, r) != 0) {
    lf_roce_tp2_destroy(r);
    return NULL;
  }
  r->proxy_started = 1;
  return r;
}

int lf_roce_tp2_try_allreduce_f32(
  struct lf_roce_tp2 *r,
  uintptr_t send_addr,
  uintptr_t recv_addr,
  size_t count,
  uintptr_t prefetch_addr,
  uint32_t prefetch_bytes,
  void *stream
) {
  if (r == NULL || atomic_load(&r->failed) != 0 || count == 0 ||
      count * sizeof(float) > LF_ROCE_MAX_BYTES) {
    return 0;
  }
  uint32_t n = (uint32_t)count;
  uintptr_t pf_ptr = prefetch_addr;
  uint32_t pf_bytes = prefetch_bytes;
  void *args[8] = {
    &send_addr,
    &recv_addr,
    &r->d_send_buf,
    &r->d_recv_buf,
    &r->d_doorbell,
    &n,
    &pf_ptr,
    &pf_bytes,
  };
  if (r->cu_launch_kernel(r->cu_fn, 1, 1, 1, 512, 1, 1, 0, stream, args, NULL) != 0) {
    atomic_store(&r->failed, 1);
    return -1;
  }
  return 1;
}

#else

void lf_roce_tp2_destroy(struct lf_roce_tp2 *r) { (void)r; }
struct lf_roce_tp2 *lf_roce_tp2_try_init(lf_nccl_communicator *c) { (void)c; return NULL; }
int lf_roce_tp2_try_allreduce_f32(
  struct lf_roce_tp2 *r, uintptr_t s, uintptr_t d, size_t n, uintptr_t pf, uint32_t pfb, void *st
) { (void)r; (void)s; (void)d; (void)n; (void)pf; (void)pfb; (void)st; return 0; }

#endif

/* MoonBit owns the handle from prepare to close. On connection failure
   lf_roce_connect consumes the resource and clears the handle. */
MOONBIT_FFI_EXPORT int32_t lf_roce_open_direct(uint64_t *state, uint8_t *hello) {
#if defined(__linux__)
  *state = (uintptr_t)lf_roce_prepare(NULL, hello);
  return *state != 0;
#else
  (void)state; (void)hello; return 0;
#endif
}

MOONBIT_FFI_EXPORT int32_t lf_roce_link_direct(uint64_t *state, const uint8_t *peer, uint8_t *layout) {
#if defined(__linux__)
  lf_roce_handshake hs;
  memcpy(&hs, peer, sizeof(hs));
  struct lf_roce_tp2 *r = (void *)(uintptr_t)*state;
  if (!r || r->proxy_started) return 0;
  if (!lf_roce_connect(r, &hs)) { *state = 0; return 0; }
  uint64_t addresses[] = {r->d_send_buf, r->d_recv_buf, r->d_doorbell};
  memcpy(layout, addresses, sizeof(addresses));
  return 1;
#else
  (void)state; (void)peer; (void)layout; return 0;
#endif
}

MOONBIT_FFI_EXPORT void lf_roce_close_direct(uint64_t *state) {
  lf_roce_tp2_destroy((struct lf_roce_tp2 *)(uintptr_t)*state);
  *state = 0;
}
