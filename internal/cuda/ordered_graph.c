#include "ordered_executor_internal.h"

#include <stdint.h>

#define CUDA_SUCCESS 0
#define CU_STREAM_CAPTURE_MODE_THREAD_LOCAL 1

static int lf_ordered_graph_api_available(const lf_cuda_api *api) {
  return api != NULL && api->graph_available != 0 &&
    api->cuStreamBeginCapture != NULL && api->cuStreamEndCapture != NULL &&
    api->cuGraphInstantiateWithFlags != NULL && api->cuGraphDestroy != NULL &&
    api->cuGraphExecDestroy != NULL && api->cuGraphLaunch != NULL;
}

typedef struct {
  CUstream prefetch, compute;
  CUevent fork, join;
} lf_capture_branches;

static void lf_clear_branches(lf_cuda_api *api, lf_capture_branches *b) {
  if (b->compute) api->cuStreamDestroy(b->compute);
  if (b->prefetch) api->cuStreamDestroy(b->prefetch);
  if (b->fork) api->cuEventDestroy(b->fork);
  if (b->join) api->cuEventDestroy(b->join);
}

static int32_t lf_prepare_branches(lf_ordered_executor *e, lf_capture_branches *b) {
  int lookahead = 0, parallel = 0, open = 0;
  for (int32_t i = 0; i < e->kernel_count; ++i) {
    switch (e->kernels[i].function->capture_role) {
      case LF_CAPTURE_PREFETCH: lookahead = 1; break;
      case LF_CAPTURE_OVERLAP:
        if (open) return LF_INVALID_ARGUMENT;
        parallel = open = 1;
        break;
      case LF_CAPTURE_JOIN:
        if (!open) return LF_INVALID_ARGUMENT;
        open = 0;
        break;
      default: break;
    }
  }
  if (open) return LF_INVALID_ARGUMENT;
  if (!parallel && !lookahead) return LF_OK;
  lf_cuda_api *api = e->context->api;
  if (!api->cuStreamWaitEvent || !api->cuEventCreate || !api->cuEventRecord ||
      !api->cuEventDestroy || !api->cuStreamCreate || !api->cuStreamDestroy)
    return LF_UNSUPPORTED;
  if ((lookahead && api->cuStreamCreate(&b->prefetch, 1)) ||
      (parallel && api->cuStreamCreate(&b->compute, 1)) ||
      api->cuEventCreate(&b->fork, 2) || api->cuEventCreate(&b->join, 2)) {
    lf_clear_branches(api, b);
    return LF_DRIVER_FAILURE;
  }
  return LF_OK;
}

// Stream dependencies become graph edges at capture time. The prefetch
// stream only reads immutable weights and rejoins once at the end.
static int32_t lf_ordered_capture_launches(lf_ordered_executor *executor,
                                           lf_capture_branches *b) {
  lf_cuda_api *api = executor->context->api;
  CUstream main = (CUstream)executor->stream->handle;
  for (int32_t i = 0; i < executor->kernel_count; ++i) {
    lf_ordered_kernel *k = &executor->kernels[i];
    enum lf_capture_role role = k->function->capture_role;
    if (role == LF_CAPTURE_MAIN) {
      int32_t status = lf_ordered_launch_record(executor, k);
      if (status != LF_OK) return status;
    } else if (role == LF_CAPTURE_JOIN) {
      if (api->cuEventRecord(b->join, b->compute) ||
          api->cuStreamWaitEvent(main, b->join, 0)) return LF_DRIVER_FAILURE;
    } else {
      CUstream side = role == LF_CAPTURE_OVERLAP ? b->compute : b->prefetch;
      int32_t *d = k->dimensions;
      if (api->cuEventRecord(b->fork, main) ||
          api->cuStreamWaitEvent(side, b->fork, 0) ||
          api->cuLaunchKernel(k->function->handle, d[0], d[1], d[2],
              d[3], d[4], d[5], d[6], side, k->kernel_parameters, NULL))
        return LF_DRIVER_FAILURE;
    }
  }
  if (b->prefetch && (api->cuEventRecord(b->join, b->prefetch) ||
      api->cuStreamWaitEvent(main, b->join, 0))) return LF_DRIVER_FAILURE;
  return LF_OK;
}

int32_t lf_ordered_graph_prepare(
  lf_ordered_executor *executor,
  int32_t policy
) {
  if (executor == NULL ||
      (policy != LF_ORDERED_EAGER_ONLY &&
       policy != LF_ORDERED_CAPTURE_REQUIRED &&
       policy != LF_ORDERED_CAPTURE_WITH_EAGER_FALLBACK)) {
    return LF_INVALID_ARGUMENT;
  }
  executor->execution_mode = LF_ORDERED_MODE_EAGER;
  executor->graph_exec = NULL;
  if (policy == LF_ORDERED_EAGER_ONLY) return LF_OK;
  lf_cuda_api *api = executor->context->api;
  if (!lf_ordered_graph_api_available(api)) {
    return policy == LF_ORDERED_CAPTURE_WITH_EAGER_FALLBACK
      ? LF_OK
      : LF_UNSUPPORTED;
  }
  int32_t result = lf_context_current(executor->context);
  if (result != LF_OK) return result;
  CUstream stream = (CUstream)executor->stream->handle;
  lf_capture_branches branches = {0};
  result = lf_prepare_branches(executor, &branches);
  if (result != LF_OK) return result;
  result = lf_cuda_map_result(api->cuStreamBeginCapture(
    stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL
  ));
  if (result != LF_OK) {
    lf_clear_branches(api, &branches);
    return result;
  }
  int32_t launch_result = lf_ordered_capture_launches(executor, &branches);
  CUgraph graph = NULL;
  int32_t end_result = lf_cuda_map_result(api->cuStreamEndCapture(
    stream, &graph
  ));
  lf_clear_branches(api, &branches);
  executor->graph = graph;
  if (launch_result != LF_OK || end_result != LF_OK || graph == NULL) {
    return launch_result != LF_OK ? launch_result :
      (end_result != LF_OK ? end_result : LF_DRIVER_FAILURE);
  }
  result = lf_cuda_map_result(api->cuGraphInstantiateWithFlags(
    &executor->graph_exec, executor->graph, 0
  ));
  int32_t destroy_result = lf_cuda_map_result(
    api->cuGraphDestroy(executor->graph)
  );
  if (destroy_result == LF_OK) executor->graph = NULL;
  if (result != LF_OK || destroy_result != LF_OK ||
      executor->graph_exec == NULL) {
    return result != LF_OK ? result :
      (destroy_result != LF_OK ? destroy_result : LF_DRIVER_FAILURE);
  }
  executor->execution_mode = LF_ORDERED_MODE_CAPTURED;
  return LF_OK;
}

int32_t lf_ordered_graph_launch(lf_ordered_executor *executor) {
  if (executor == NULL || executor->graph_exec == NULL ||
      executor->execution_mode != LF_ORDERED_MODE_CAPTURED) {
    return LF_INVALID_ARGUMENT;
  }
  int32_t result = lf_context_current(executor->context);
  if (result != LF_OK) return result;
  return lf_cuda_map_result(executor->context->api->cuGraphLaunch(
    executor->graph_exec, (CUstream)executor->stream->handle
  ));
}

int32_t lf_ordered_graph_destroy(lf_ordered_executor *executor) {
  if (executor == NULL) return LF_INVALID_ARGUMENT;
  if (executor->capture_active) {
    int32_t cancel = lf_ordered_capture_cancel(executor);
    if (cancel != LF_OK) return cancel;
  }
  if (executor->graph_exec == NULL && executor->graph == NULL) return LF_OK;
  int32_t result = lf_context_current(executor->context);
  if (result != LF_OK) return result;
  if (executor->graph_exec != NULL) {
    int32_t destroy = lf_cuda_map_result(
      executor->context->api->cuGraphExecDestroy(executor->graph_exec)
    );
    if (destroy == LF_OK) {
      executor->graph_exec = NULL;
    } else {
      result = destroy;
    }
  }
  if (executor->graph != NULL) {
    int32_t destroy = lf_cuda_map_result(
      executor->context->api->cuGraphDestroy(executor->graph)
    );
    if (destroy == LF_OK) {
      executor->graph = NULL;
    } else if (result == LF_OK) {
      result = destroy;
    }
  }
  return result;
}

/* Startup-only composition: the immutable kernel records retain operands;
 * external same-stream effects may be inserted between those records. */
MOONBIT_FFI_EXPORT int32_t lunaflux_cuda_ordered_capture_begin(lf_ordered_executor *e) {
  int32_t status = lf_ordered_operation_begin(e);
  if (status != LF_OK) return status;
  if (e->capture_active || e->execution_mode != LF_ORDERED_MODE_EAGER ||
      atomic_load(&e->phase) != LF_ORDERED_IDLE || atomic_load(&e->next_kernel) != 0) {
    status = LF_INVALID_ARGUMENT;
  } else if (!lf_ordered_graph_api_available(e->context->api)) {
    status = LF_UNSUPPORTED;
  } else if ((status = lf_context_current(e->context)) == LF_OK) {
    status = lf_cuda_map_result(e->context->api->cuStreamBeginCapture(
      (CUstream)e->stream->handle, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL));
    if (status == LF_OK) e->capture_active = 1;
  }
  lf_ordered_operation_end(e);
  return status;
}

int32_t lf_ordered_capture_cancel(lf_ordered_executor *e) {
  if (!e->capture_active) return LF_OK;
  int32_t status = lf_context_current(e->context);
  if (status != LF_OK) return status;
  CUgraph graph = NULL;
  /* An invalidated capture returns an error but still terminates capture. */
  (void)e->context->api->cuStreamEndCapture((CUstream)e->stream->handle, &graph);
  e->capture_active = 0;
  e->graph = graph;
  atomic_store(&e->phase, LF_ORDERED_COMPLETE);
  return LF_OK;
}

MOONBIT_FFI_EXPORT int32_t lunaflux_cuda_ordered_capture_end(lf_ordered_executor *e) {
  int32_t status = lf_ordered_operation_begin(e);
  if (status != LF_OK) return status;
  if (!e->capture_active || atomic_load(&e->next_kernel) != e->kernel_count) {
    status = LF_INVALID_ARGUMENT;
  } else if ((status = lf_context_current(e->context)) == LF_OK) {
    status = lf_cuda_map_result(e->context->api->cuStreamEndCapture(
      (CUstream)e->stream->handle, &e->graph));
    e->capture_active = 0;
    atomic_store(&e->phase, LF_ORDERED_IDLE);
    atomic_store(&e->next_kernel, 0);
    if (status == LF_OK && e->graph != NULL) {
      status = lf_cuda_map_result(e->context->api->cuGraphInstantiateWithFlags(&e->graph_exec, e->graph, 0));
      if (status == LF_OK) {
        status = lf_cuda_map_result(e->context->api->cuGraphDestroy(e->graph));
        if (status == LF_OK) { e->graph = NULL; e->execution_mode = LF_ORDERED_MODE_CAPTURED; }
      }
    } else if (status == LF_OK) { status = LF_DRIVER_FAILURE; }
  }
  lf_ordered_operation_end(e);
  return status;
}

/* Drop graph references before NCCL abort: NCCL may otherwise wait for its
 * graph user objects. Keep kernel/operand/stream leases until explicit drain. */
MOONBIT_FFI_EXPORT int32_t lunaflux_cuda_ordered_capture_discard(lf_ordered_executor *e) {
  int32_t status = lf_ordered_operation_begin(e);
  if (status != LF_OK) return status;
  status = lf_ordered_graph_destroy(e);
  if (status == LF_OK) e->execution_mode = LF_ORDERED_MODE_EAGER;
  lf_ordered_operation_end(e);
  return status;
}

MOONBIT_FFI_EXPORT
int32_t lunaflux_cuda_ordered_executor_launch_captured(
  lf_ordered_executor *executor
) {
  if (executor == NULL) return LF_CLOSED;
  int32_t result = lf_ordered_operation_begin(executor);
  if (result != LF_OK) return result;
  if (atomic_load(&executor->phase) != LF_ORDERED_IDLE ||
      atomic_load(&executor->next_kernel) != 0 ||
      executor->execution_mode != LF_ORDERED_MODE_CAPTURED) {
    result = LF_INVALID_ARGUMENT;
  } else {
    result = lf_ordered_graph_launch(executor);
    if (result == LF_OK) {
      atomic_store(&executor->next_kernel, executor->kernel_count);
      atomic_store(&executor->phase, LF_ORDERED_ENQUEUED);
    }
  }
  lf_ordered_operation_end(executor);
  return result;
}

MOONBIT_FFI_EXPORT
int32_t lunaflux_cuda_ordered_executor_mode(lf_ordered_executor *executor) {
  if (executor == NULL || atomic_load(&executor->state) != LF_RESOURCE_LIVE) {
    return LF_CLOSED;
  }
  return executor->execution_mode;
}
