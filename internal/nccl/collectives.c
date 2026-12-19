#include "nccl_abi.h"

#include <limits.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define NCCL_SUCCESS 0
#define NCCL_IN_PROGRESS 7
#define NCCL_SUM 0
#define NCCL_BFLOAT16 9
#define NCCL_FLOAT32 7
#define LF_NCCL_ALL_REDUCE 1
#define LF_NCCL_ALL_GATHER 2

static int32_t lf_nccl_map_interop_status(int32_t status) {
  if (status == LF_DEVICE_INTEROP_OK) return LF_NCCL_OK;
  if (status == LF_DEVICE_INTEROP_CLOSED) return LF_NCCL_CLOSED;
  if (status == LF_DEVICE_INTEROP_BUSY) return LF_NCCL_BUSY;
  if (status == LF_DEVICE_INTEROP_INVALID_ARGUMENT ||
      status == LF_DEVICE_INTEROP_SIZE_OVERFLOW) {
    return LF_NCCL_INVALID_ARGUMENT;
  }
  return LF_NCCL_RUNTIME_FAILURE;
}

static int32_t lf_nccl_element_bytes(int64_t elements, int32_t element_bytes, size_t *bytes) {
  if (elements <= 0 || (uint64_t)elements > SIZE_MAX / (size_t)element_bytes ||
      elements > INT64_MAX / element_bytes) {
    return LF_NCCL_INVALID_ARGUMENT;
  }
  *bytes = (size_t)elements * (size_t)element_bytes;
  return LF_NCCL_OK;
}

static int32_t lf_nccl_validate_shape(
  lf_nccl_communicator *communicator,
  int32_t collective_kind,
  int32_t element_bytes,
  int64_t send_elements,
  int64_t receive_elements,
  size_t *send_bytes,
  size_t *receive_bytes,
  int32_t *alias_rule,
  int64_t *send_relative_offset
) {
  int32_t status = lf_nccl_element_bytes(send_elements, element_bytes, send_bytes);
  if (status == LF_NCCL_OK) {
    status = lf_nccl_element_bytes(receive_elements, element_bytes, receive_bytes);
  }
  if (status != LF_NCCL_OK) return status;
  if (collective_kind == LF_NCCL_ALL_REDUCE) {
    if (send_elements != receive_elements) return LF_NCCL_INVALID_ARGUMENT;
    *alias_rule = LF_DEVICE_INTEROP_EXACT_OR_DISJOINT;
    *send_relative_offset = 0;
    return LF_NCCL_OK;
  }
  if (collective_kind != LF_NCCL_ALL_GATHER ||
      send_elements > INT64_MAX / communicator->world_size ||
      receive_elements != send_elements * communicator->world_size ||
      (uint64_t)communicator->rank > INT64_MAX / *send_bytes) {
    return LF_NCCL_INVALID_ARGUMENT;
  }
  *alias_rule = LF_DEVICE_INTEROP_SLICE_OR_DISTINCT;
  *send_relative_offset = (int64_t)((size_t)communicator->rank * *send_bytes);
  return LF_NCCL_OK;
}

void lf_nccl_release_in_flight(lf_nccl_communicator *communicator) {
  if (communicator != NULL) {
    lf_device_collective_lease_release(&communicator->in_flight_lease);
    for (int32_t i = 0; i < communicator->deferred_count; ++i)
      lf_device_collective_lease_release(&communicator->deferred_leases[i]);
    communicator->deferred_count = 0;
    communicator->deferred_stream = NULL;
  }
}

int32_t lf_nccl_communicator_submit_typed(
  lf_nccl_communicator *communicator,
  int32_t element_bytes,
  uint64_t generation,
  uint64_t plan_sequence,
  uint64_t collective_sequence,
  int32_t operation_id,
  int32_t collective_kind,
  lf_device_context_token *context,
  lf_device_region_token *send,
  int64_t send_offset,
  int64_t send_elements,
  lf_device_region_token *receive,
  int64_t receive_offset,
  int64_t receive_elements,
  lf_device_queue_token *stream
) {
  if (element_bytes != 2 && element_bytes != 4) return LF_NCCL_INVALID_ARGUMENT;
  int32_t datatype = element_bytes == 2 ? NCCL_BFLOAT16 : NCCL_FLOAT32;
  int32_t status = lf_nccl_collective_begin(
    communicator,
    generation,
    plan_sequence,
    collective_sequence,
    operation_id,
    collective_kind
  );
  if (status != LF_NCCL_OK) return status;
  if (communicator->deferred_count != 0 &&
      (plan_sequence != communicator->last_plan_sequence ||
       communicator->deferred_count >= communicator->deferred_capacity)) {
    atomic_store(&communicator->operation_lock, 0);
    return LF_NCCL_BUSY;
  }
  size_t send_bytes = 0;
  size_t receive_bytes = 0;
  int32_t alias_rule = 0;
  int64_t send_relative_offset = 0;
  status = lf_nccl_validate_shape(
    communicator,
    collective_kind,
    element_bytes,
    send_elements,
    receive_elements,
    &send_bytes,
    &receive_bytes,
    &alias_rule,
    &send_relative_offset
  );
  if (status == LF_NCCL_OK &&
      (communicator->api->all_reduce == NULL ||
       communicator->api->all_gather == NULL)) {
    status = LF_NCCL_UNAVAILABLE;
  }
  if (status == LF_NCCL_OK) {
    status = lf_nccl_map_interop_status(
      lf_device_collective_lease_acquire(
        &communicator->in_flight_lease,
        &communicator->context_lease,
        context,
        send,
        send_offset,
        (int64_t)send_bytes,
        receive,
        receive_offset,
        (int64_t)receive_bytes,
        stream,
        element_bytes,
        alias_rule,
        send_relative_offset
      )
    );
  }
  uintptr_t send_address = 0;
  uintptr_t receive_address = 0;
  void *queue_token = NULL;
  if (status == LF_NCCL_OK) {
    status = lf_nccl_map_interop_status(lf_device_collective_lease_view(
      &communicator->in_flight_lease,
      &send_address,
      &receive_address,
      &queue_token
    ));
  }
  if (status != LF_NCCL_OK) {
    lf_nccl_collective_fail(communicator);
    return status;
  }
  if (communicator->deferred_count != 0 &&
      queue_token != communicator->deferred_stream) {
    lf_nccl_collective_fail(communicator);
    return LF_NCCL_INVALID_ARGUMENT;
  }
  communicator->in_flight_plan_sequence = plan_sequence;
  communicator->in_flight_collective_sequence = collective_sequence;
  communicator->in_flight_operation_id = operation_id;
  communicator->phase = LF_NCCL_PHASE_IN_FLIGHT;
  lf_nccl_result result = NCCL_SUCCESS;
  int roce_rc = 0;
  if (collective_kind == LF_NCCL_ALL_REDUCE && datatype == NCCL_FLOAT32 &&
      communicator->roce != NULL) {
    roce_rc = lf_roce_tp2_try_allreduce_f32(
      communicator->roce,
      send_address,
      receive_address,
      (size_t)send_elements,
      0,
      0,
      queue_token
    );
  }
  if (roce_rc < 0) {
    result = LF_NCCL_RUNTIME_FAILURE;
  } else if (roce_rc == 0) {
    result = collective_kind == LF_NCCL_ALL_REDUCE
      ? communicator->api->all_reduce(
          (const void *)send_address,
          (void *)receive_address,
          (size_t)send_elements,
          datatype,
          NCCL_SUM,
          communicator->handle,
          queue_token
        )
      : communicator->api->all_gather(
          (const void *)send_address,
          (void *)receive_address,
          (size_t)send_elements,
          datatype,
          communicator->handle,
          queue_token
        );
  }
  if (result != NCCL_SUCCESS && result != NCCL_IN_PROGRESS) {
    lf_nccl_collective_fail(communicator);
    return LF_NCCL_RUNTIME_FAILURE;
  }
  atomic_store(&communicator->operation_lock, 0);
  return LF_NCCL_OK;
}

int32_t lf_nccl_communicator_submit_bf16(
  lf_nccl_communicator *communicator,
  uint64_t generation,
  uint64_t plan_sequence,
  uint64_t collective_sequence,
  int32_t operation_id,
  int32_t collective_kind,
  lf_device_context_token *context,
  lf_device_region_token *send,
  int64_t send_offset,
  int64_t send_elements,
  lf_device_region_token *receive,
  int64_t receive_offset,
  int64_t receive_elements,
  lf_device_queue_token *stream
) {
  return lf_nccl_communicator_submit_typed(
    communicator,
    2,
    generation,
    plan_sequence,
    collective_sequence,
    operation_id,
    collective_kind,
    context,
    send,
    send_offset,
    send_elements,
    receive,
    receive_offset,
    receive_elements,
    stream
  );
}

MOONBIT_FFI_EXPORT
int32_t lunaflux_nccl_communicator_submit_typed(
  lf_nccl_communicator *communicator,
  int32_t element_bytes,
  uint64_t generation,
  uint64_t plan_sequence,
  uint64_t collective_sequence,
  int32_t operation_id,
  int32_t collective_kind,
  lf_device_context_token *context,
  lf_device_region_token *send,
  int64_t send_offset,
  int64_t send_elements,
  lf_device_region_token *receive,
  int64_t receive_offset,
  int64_t receive_elements,
  lf_device_queue_token *stream
) {
  return lf_nccl_communicator_submit_typed(
    communicator, element_bytes, generation, plan_sequence, collective_sequence,
    operation_id, collective_kind, context, send, send_offset, send_elements,
    receive, receive_offset, receive_elements, stream
  );
}

/* Async success means NCCL has issued its CUDA work, not that the GPU has
 * finished. Only then may the caller append events to the same stream. */
MOONBIT_FFI_EXPORT
int32_t lunaflux_nccl_communicator_poll_submitted(lf_nccl_communicator *communicator) {
  if (communicator == NULL) return LF_NCCL_INVALID_ARGUMENT;
  if (atomic_load(&communicator->state) != LF_NCCL_RESOURCE_LIVE) return LF_NCCL_CLOSED;
  int unlocked = 0;
  if (!atomic_compare_exchange_strong(&communicator->operation_lock, &unlocked, 1)) return LF_NCCL_BUSY;
  if (communicator->phase != LF_NCCL_PHASE_IN_FLIGHT) {
    int32_t status = communicator->phase == LF_NCCL_PHASE_FAILED ? LF_NCCL_FAILED : LF_NCCL_INVALID_ARGUMENT;
    atomic_store(&communicator->operation_lock, 0);
    return status;
  }
  lf_nccl_result async_status = NCCL_IN_PROGRESS;
  lf_nccl_result result = communicator->api->comm_get_async_error(communicator->handle, &async_status);
  if (result == NCCL_IN_PROGRESS || (result == NCCL_SUCCESS && async_status == NCCL_IN_PROGRESS)) {
    atomic_store(&communicator->operation_lock, 0);
    return 0;
  }
  if (result != NCCL_SUCCESS || async_status != NCCL_SUCCESS) {
    lf_nccl_collective_fail(communicator);
    return LF_NCCL_RUNTIME_FAILURE;
  }
  atomic_store(&communicator->operation_lock, 0);
  return 1;
}

int32_t lf_nccl_communicator_poll_collective(
  lf_nccl_communicator *communicator,
  int32_t *completed
) {
  if (communicator == NULL || completed == NULL) {
    return LF_NCCL_INVALID_ARGUMENT;
  }
  *completed = 0;
  if (atomic_load(&communicator->state) != LF_NCCL_RESOURCE_LIVE) {
    return LF_NCCL_CLOSED;
  }
  int unlocked = 0;
  if (!atomic_compare_exchange_strong(
        &communicator->operation_lock,
        &unlocked,
        1
      )) {
    return LF_NCCL_BUSY;
  }
  if (communicator->phase == LF_NCCL_PHASE_FAILED) {
    atomic_store(&communicator->operation_lock, 0);
    return LF_NCCL_FAILED;
  }
  if (communicator->phase != LF_NCCL_PHASE_IN_FLIGHT) {
    atomic_store(&communicator->operation_lock, 0);
    return LF_NCCL_INVALID_ARGUMENT;
  }
  lf_nccl_result async_status = NCCL_IN_PROGRESS;
  lf_nccl_result result = communicator->api->comm_get_async_error(
    communicator->handle,
    &async_status
  );
  if (result == NCCL_IN_PROGRESS ||
      (result == NCCL_SUCCESS && async_status == NCCL_IN_PROGRESS)) {
    atomic_store(&communicator->operation_lock, 0);
    return LF_NCCL_OK;
  }
  if (result != NCCL_SUCCESS || async_status != NCCL_SUCCESS) {
    lf_nccl_collective_fail(communicator);
    return LF_NCCL_RUNTIME_FAILURE;
  }
  int32_t queue_completed = 0;
  int32_t query_status = lf_nccl_map_interop_status(
    lf_device_collective_lease_query(
      &communicator->in_flight_lease,
      &queue_completed
    )
  );
  if (query_status != LF_NCCL_OK) {
    lf_nccl_collective_fail(communicator);
    return query_status;
  }
  if (queue_completed == 0) {
    atomic_store(&communicator->operation_lock, 0);
    return LF_NCCL_OK;
  }
  uint64_t plan_sequence = communicator->in_flight_plan_sequence;
  uint64_t collective_sequence =
    communicator->in_flight_collective_sequence;
  int32_t operation_id = communicator->in_flight_operation_id;
  lf_nccl_release_in_flight(communicator);
  *completed = 1;
  lf_nccl_collective_commit(
    communicator,
    plan_sequence,
    collective_sequence,
    operation_id
  );
  return LF_NCCL_OK;
}

MOONBIT_FFI_EXPORT
int32_t lunaflux_nccl_communicator_poll_collective_state(
  lf_nccl_communicator *communicator
) {
  int32_t completed = 0;
  int32_t status = lf_nccl_communicator_poll_collective(
    communicator,
    &completed
  );
  return status == LF_NCCL_OK ? completed : status;
}

/* Startup allocation only. The bounded lease bank belongs to the communicator,
 * not to a caller that could disappear while device work is outstanding. */
MOONBIT_FFI_EXPORT
int32_t lunaflux_nccl_prepare_deferred(lf_nccl_communicator *c, int32_t capacity) {
  if (c == NULL || capacity <= 0 || (size_t)capacity > SIZE_MAX / sizeof(lf_device_collective_lease))
    return LF_NCCL_INVALID_ARGUMENT;
  if (atomic_load(&c->state) != LF_NCCL_RESOURCE_LIVE) return LF_NCCL_CLOSED;
  if (c->phase != LF_NCCL_PHASE_READY || c->deferred_count != 0) return LF_NCCL_BUSY;
  if (c->deferred_capacity >= capacity) return LF_NCCL_OK;
  lf_device_collective_lease *leases = calloc((size_t)capacity, sizeof(*leases));
  if (leases == NULL) return LF_NCCL_RUNTIME_FAILURE;
  free(c->deferred_leases);
  c->deferred_leases = leases;
  c->deferred_capacity = capacity;
  return LF_NCCL_OK;
}

/* Thread-confined, like submit/poll. Advance the submission cursor without
 * releasing resources or claiming completion. Never query the device here. */
MOONBIT_FFI_EXPORT
int32_t lunaflux_nccl_defer_submitted(lf_nccl_communicator *c) {
  if (c == NULL || c->deferred_count >= c->deferred_capacity) return LF_NCCL_INVALID_ARGUMENT;
  int32_t submitted = lunaflux_nccl_communicator_poll_submitted(c);
  if (submitted != 1) return submitted;
  uintptr_t send = 0, receive = 0;
  void *stream = NULL;
  int32_t status = lf_device_collective_lease_view(&c->in_flight_lease, &send, &receive, &stream);
  if (status != LF_DEVICE_INTEROP_OK) { lf_nccl_collective_fail(c); return LF_NCCL_RUNTIME_FAILURE; }
  c->deferred_stream = stream;
  memcpy(&c->deferred_leases[c->deferred_count++], &c->in_flight_lease, sizeof(c->in_flight_lease));
  memset(&c->in_flight_lease, 0, sizeof(c->in_flight_lease));
  lf_nccl_collective_commit(c, c->in_flight_plan_sequence, c->in_flight_collective_sequence, c->in_flight_operation_id);
  return 1;
}

/* All deferred sites share one stream and one frame. Its last lease observes
 * the terminal stream fence, so one query retires every retained operand. */
MOONBIT_FFI_EXPORT
int32_t lunaflux_nccl_poll_deferred(lf_nccl_communicator *c) {
  if (c == NULL) return LF_NCCL_INVALID_ARGUMENT;
  if (c->graph_in_flight) return LF_NCCL_BUSY;
  if (atomic_load(&c->state) != LF_NCCL_RESOURCE_LIVE) return LF_NCCL_CLOSED;
  if (c->phase == LF_NCCL_PHASE_FAILED) return LF_NCCL_FAILED;
  if (c->phase != LF_NCCL_PHASE_READY) return LF_NCCL_BUSY;
  if (c->deferred_count == 0) return 1;
  lf_nccl_result async = NCCL_IN_PROGRESS;
  lf_nccl_result result = c->api->comm_get_async_error(c->handle, &async);
  if (result == NCCL_IN_PROGRESS || (result == NCCL_SUCCESS && async == NCCL_IN_PROGRESS)) return 0;
  if (result != NCCL_SUCCESS || async != NCCL_SUCCESS) {
    lf_nccl_collective_fail(c); return LF_NCCL_RUNTIME_FAILURE;
  }
  int32_t completed = 0;
  int32_t status = lf_device_collective_lease_query(&c->deferred_leases[c->deferred_count - 1], &completed);
  if (status != LF_DEVICE_INTEROP_OK) { lf_nccl_collective_fail(c); return LF_NCCL_RUNTIME_FAILURE; }
  if (!completed) return 0;
  lf_nccl_release_in_flight(c);
  return 1;
}
