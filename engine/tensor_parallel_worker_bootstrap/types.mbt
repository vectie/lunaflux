///|
/// Canonical identity of one complete same-host tensor-parallel bootstrap.
#derive(Debug, Eq)
pub struct TensorParallelGroupBootstrapDigest {
  priv hex : String
}

///|
/// Canonical identity of the admitted same-host topology.
#derive(Debug, Eq)
pub struct TensorParallelTopologyDigest {
  priv hex : String
}

///|
/// Canonical identity of one exact dense-worker startup contract.
#derive(Debug, Eq)
pub struct TensorParallelWorkerContractDigest {
  priv hex : String
}

///|
/// Canonical identity of one exact rank-local execution view.
#derive(Debug, Eq)
pub struct TensorParallelDevicePlanDigest {
  priv hex : String
}

///|
/// Wire identity copied from one output-only rank-local KV binding proof.
#derive(Debug, Eq)
pub struct TensorParallelKvBindingDigest {
  priv hex : String
}

///|
/// Immutable, authority-free rank-specific bootstrap envelope. The opaque
/// rendezvous value grants no device, communicator, context, or root access.
pub struct TensorParallelRankBootstrapEnvelope {
  priv identity : @spec.ModelIdentity
  priv model_generation_value : UInt64
  priv group_generation_value : UInt64
  priv rank : Int32
  priv world_size : Int32
  priv device_ordinal : Int32
  priv collective_runtime_version_code : Int32
  priv network_lease_millis : UInt64
  priv group_digest : TensorParallelGroupBootstrapDigest
  priv topology_digest : TensorParallelTopologyDigest
  priv worker_digest : TensorParallelWorkerContractDigest
  priv device_plan_digest : TensorParallelDevicePlanDigest
  priv execution_plan_digest_sha256 : String
  priv collective_digest : @device.TensorCollectiveContractDigest
  priv kv_digest : TensorParallelKvBindingDigest
  priv rendezvous_id : @device.TensorCollectiveGroupId
}

///|
/// Immutable startup admission for one complete, rank-ordered local group.
/// It owns no worker, plan buffer, communicator, scheduler state, or backend
/// handle.
pub struct TensorParallelGroupBootstrap {
  priv identity : @spec.ModelIdentity
  priv model_generation_value : UInt64
  priv group_generation_value : UInt64
  priv collective_runtime_version_code : Int32
  priv topology_digest : TensorParallelTopologyDigest
  priv digest : TensorParallelGroupBootstrapDigest
  priv template_digest_sha256 : String
  priv envelopes : ReadOnlyArray[TensorParallelRankBootstrapEnvelope]
  priv worker_contracts : ReadOnlyArray[@worker_wire.WorkerStartupContract]
}

///|
/// Startup-owned fixed storage for one rank envelope frame.
pub struct TensorParallelRankEnvelopeFrameBuffer {
  priv storage : FixedArray[Byte]
  priv mut epoch : UInt64
  priv mut length : Int32
}

///|
/// Authenticated immutable view of one frame-buffer epoch.
#valtype
pub struct ValidatedTensorParallelRankEnvelopeFrame(
  TensorParallelRankEnvelopeFrameBuffer,
  UInt64,
)

///|
priv struct RankBootstrapClaim {
  identity : @spec.ModelIdentity
  model_generation_value : UInt64
  group_generation_value : UInt64
  rank : Int32
  world_size : Int32
  device_ordinal : Int32
  worker_digest : TensorParallelWorkerContractDigest
  device_plan_digest : TensorParallelDevicePlanDigest
  execution_plan_digest_sha256 : String
  collective_digest : @device.TensorCollectiveContractDigest
  kv_digest : TensorParallelKvBindingDigest
}
