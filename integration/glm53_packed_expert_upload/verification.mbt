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
pub fn GlmDecoderStage::verification_bytes(self : Self) -> Int64 {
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
  guard self.status is Ready else { raise InvalidArgument(DeviceCopyCreate) }
  let state = []
  for layer in self.decoder.layers {
    match layer {
      Recurrent(r) => r.program.append_state(state)
      Sparse(s) => s.decoder.append_metadata(state)
    }
  }
  state
}
