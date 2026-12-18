///|
/// Rank zero borrows the resident embedding, final norm and low vocabulary
/// shard. No independent copy of these large tensors is needed by a proposer.
pub fn GlmDecoderStage::proposal_tables(
  self : Self,
) -> (@device.Allocation, @device.Allocation, @device.Allocation) raise {
  guard self.status is Ready && self.decoder.tensor_group == Some((0, 2)) else {
    raise @device.DeviceError::InvalidArgument(OrderedExecutorCreate)
  }
  let w = self.text.weights
  (w.allocation(0), w.allocation(1), w.allocation(2))
}

///|
/// Borrow the rank-one output rows after checkpoint upload. The proposer
/// packs a separate table and never modifies the target projection.
pub fn GlmDecoderStage::upper_proposal_table(
  self : Self,
) -> @device.Allocation raise {
  guard self.status is Ready &&
    self.decoder.tensor_group == Some((1, 2)) &&
    self.text.boundary.has_egress() else {
    raise @device.DeviceError::InvalidArgument(OrderedExecutorCreate)
  }
  self.text.weights.allocation(
    if self.text.boundary.has_ingress() {
      2
    } else {
      1
    },
  )
}

///|
pub fn GlmDecoderStage::verification_bytes(self : Self) -> Int64 {
  if self.decoder.retain_first {
    return 0L
  }
  self.decoder.layers.fold(init=0L, (total, layer) => {
    total +
    (match layer {
      Recurrent(r) => r.program.state_bytes()
      Sparse(s) => s.decoder.metadata_bytes()
    })
  })
}

///|
/// Borrow state until the snapshot/copy owner is closed, before layer teardown.
pub fn GlmDecoderStage::verification_state(
  self : Self,
) -> Array[@device.Allocation] raise @device.DeviceError {
  guard self.status is Ready && !self.decoder.retain_first else {
    raise InvalidArgument(DeviceCopyCreate)
  }
  let state = []
  for layer in self.decoder.layers {
    match layer {
      Recurrent(r) => r.program.append_state(state)
      Sparse(s) => s.decoder.append_metadata(state)
    }
  }
  state
}

///|
/// Restore a verified prefix after a draft miss. Only recurrent history is
/// destructive. Paged KV, ring and pool writes use absolute positions in
/// serial mode. The next append overwrites the rejected position and
/// rebuilds that pool before any query can consume it. No prefix is shared.
pub fn GlmDecoderStage::prepare_first_row_restore(
  self : Self,
  context : @device.Context,
  stream : @device.Stream,
  prefix~ : Int32 = 1,
) -> @device.DeviceCopyBatch raise {
  guard self.status is Ready &&
    self.decoder.retain_first &&
    prefix > 0 &&
    prefix < self.decoder.checkpoint_rows else {
    raise @device.DeviceError::InvalidArgument(DeviceCopyCreate)
  }
  let state = []
  for layer in self.decoder.layers {
    if layer is Recurrent(r) {
      r.program.append_state(state)
    }
  }
  let regions = state.map(buffer => {
    let stride = buffer.byte_count() / self.decoder.checkpoint_rows.to_int64()
    @device.DeviceCopyRegion::new(
      buffer,
      buffer,
      source_offset=stride * prefix.to_int64(),
      byte_count=stride,
    )
  })
  context.prepare_device_copy(stream, regions)
}
