///|
/// Direction of one startup handshake frame.
#derive(Debug, Eq)
pub(all) enum StartupFrameKind {
  Configure
  Ready
}

///|
/// Content identity of the complete admitted worker bootstrap evidence.
#derive(Debug, Eq)
pub struct WorkerBootstrapDigest(String)

///|
/// Exact model, bootstrap/source identities, generation, sequence domain, and
/// bounded runtime envelope.
#derive(Debug, Eq)
pub struct WorkerStartupContract {
  priv streaming : @streaming_ir.Capability?
  priv streaming_epoch : UInt64
  priv identity : @spec.ModelIdentity
  priv bootstrap_digest : WorkerBootstrapDigest
  priv bootstrap_source_digest : WorkerBootstrapSourceDigest
  priv device_ordinal : Int32
  priv model_generation_value : UInt64
  priv worker_limits : @worker_protocol.WorkerProtocolLimits
  priv inference_limits : @inference.InferenceLimits
  priv has_predecessor : Bool
  priv predecessor_value : UInt64
}

///|
/// Startup-owned fixed storage for one startup handshake frame.
pub struct StartupFrameBuffer {
  priv storage : FixedArray[Byte]
  priv mut epoch : UInt64
  priv mut length : Int32
}

///|
/// Authenticated immutable view of one startup-frame epoch.
#valtype
pub struct ValidatedStartupFrame(StartupFrameBuffer, UInt64)

///|
pub fn WorkerStartupContract::new(
  identity~ : @spec.ModelIdentity,
  bootstrap_digest~ : WorkerBootstrapDigest,
  bootstrap_source_digest~ : WorkerBootstrapSourceDigest,
  device_ordinal~ : Int32,
  model_generation_value~ : UInt64,
  worker_limits~ : @worker_protocol.WorkerProtocolLimits,
  inference_limits~ : @inference.InferenceLimits,
  has_predecessor~ : Bool,
  predecessor_value~ : UInt64,
  streaming? : @streaming_ir.Capability,
  streaming_epoch~ : UInt64 = 1UL,
) -> WorkerStartupContract raise WorkerWireError {
  if (streaming is Some(_) && streaming_epoch == 0UL) ||
    device_ordinal < 0 ||
    device_ordinal > 1023 ||
    model_generation_value == 0UL ||
    (
      has_predecessor &&
      (predecessor_value == 0UL || predecessor_value == 0xffffffffffffffffUL)
    ) ||
    (!has_predecessor && predecessor_value != 0UL) {
    raise InvalidFrame(StartupIdentity)
  }
  {
    streaming,
    streaming_epoch: if streaming is Some(_) {
      streaming_epoch
    } else {
      0UL
    },
    identity,
    bootstrap_digest,
    bootstrap_source_digest,
    device_ordinal,
    model_generation_value,
    worker_limits,
    inference_limits,
    has_predecessor,
    predecessor_value,
  }
}

///|
pub fn WorkerBootstrapDigest::from_sha256(
  value : String,
) -> WorkerBootstrapDigest raise WorkerWireError {
  if value.length() != 64 {
    raise InvalidFrame(StartupIdentity)
  }
  for character in value {
    if !(character is ('0'..<='9' | 'a'..<='f')) {
      raise InvalidFrame(StartupIdentity)
    }
  }
  WorkerBootstrapDigest(value)
}

///|
pub fn WorkerBootstrapDigest::as_hex(self : WorkerBootstrapDigest) -> String {
  self.0
}

///|
pub fn WorkerStartupContract::identity(
  self : WorkerStartupContract,
) -> @spec.ModelIdentity {
  self.identity
}

///|
pub fn WorkerStartupContract::bootstrap_digest(
  self : WorkerStartupContract,
) -> WorkerBootstrapDigest {
  self.bootstrap_digest
}

///|
pub fn WorkerStartupContract::bootstrap_source_digest(
  self : WorkerStartupContract,
) -> WorkerBootstrapSourceDigest {
  self.bootstrap_source_digest
}

///|
/// Returns the exact ordinal within the device set visible to the worker
/// process. This value is not a persistent hardware UUID.
pub fn WorkerStartupContract::device_ordinal(
  self : WorkerStartupContract,
) -> Int32 {
  self.device_ordinal
}

///|
pub fn WorkerStartupContract::model_generation_value(
  self : WorkerStartupContract,
) -> UInt64 {
  self.model_generation_value
}

///|
pub fn WorkerStartupContract::worker_limits(
  self : WorkerStartupContract,
) -> @worker_protocol.WorkerProtocolLimits {
  self.worker_limits
}

///|
pub fn WorkerStartupContract::inference_limits(
  self : WorkerStartupContract,
) -> @inference.InferenceLimits {
  self.inference_limits
}

///|
pub fn WorkerStartupContract::has_predecessor(
  self : WorkerStartupContract,
) -> Bool {
  self.has_predecessor
}

///|
pub fn WorkerStartupContract::predecessor_value(
  self : WorkerStartupContract,
) -> UInt64 {
  self.predecessor_value
}

///|
pub fn StartupFrameBuffer::new(streaming~ : Bool = false) -> StartupFrameBuffer {
  {
    storage: FixedArray::make(
      if streaming {
        1024
      } else {
        startup_length
      },
      b'\x00',
    ),
    epoch: 0UL,
    length: 0,
  }
}

///|
pub fn WorkerStartupContract::streaming(
  self : WorkerStartupContract,
) -> @streaming_ir.Capability? {
  self.streaming
}

///|
pub fn WorkerStartupContract::streaming_epoch(
  self : WorkerStartupContract,
) -> UInt64 {
  self.streaming_epoch
}

///|
pub fn WorkerStartupContract::with_streaming(
  self : WorkerStartupContract,
  capability : @streaming_ir.Capability,
) -> WorkerStartupContract {
  { ..self, streaming: Some(capability), streaming_epoch: 1UL, }
}

///|
pub fn StartupFrameBuffer::capacity(self : StartupFrameBuffer) -> Int32 {
  self.storage.length()
}
