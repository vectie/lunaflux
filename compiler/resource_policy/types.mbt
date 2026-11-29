///|
/// Target-independent execution choices. Geometry is supplied by a backend's
/// supported candidate set, not inferred from a model name or device string.
#derive(Eq, Debug)
pub struct Policy {
  priv id : String
  priv consumers : Int32
  priv accumulators : Int32
  priv stages : Int32
  priv tiles : Int32
  priv fragments : Int32
  priv row_tiles : Int32
  priv head_tiles : Int32
}

///|
pub extend Policy with Eq::{equal, not_equal}

///|
pub extend Policy with @debug.Debug::{to_repr}

///|
pub fn Policy::new(
  id~ : String,
  consumer_groups~ : Int32,
  live_accumulators~ : Int32,
  operand_stages~ : Int32,
  transfer_tiles~ : Int32,
  fragment_stages~ : Int32,
  row_tiles~ : Int32 = 1,
  head_tiles~ : Int32 = 1,
) -> Policy? {
  guard valid_label(id) &&
    consumer_groups > 0 &&
    live_accumulators > 0 &&
    operand_stages > 0 &&
    transfer_tiles > 0 &&
    fragment_stages > 0 &&
    fragment_stages <= transfer_tiles &&
    row_tiles > 0 &&
    head_tiles > 0 else {
    return None
  }
  Some({
    id,
    consumers: consumer_groups,
    accumulators: live_accumulators,
    stages: operand_stages,
    tiles: transfer_tiles,
    fragments: fragment_stages,
    row_tiles,
    head_tiles,
  })
}

///|
pub fn Policy::id(self : Policy) -> String {
  self.id
}

///|
pub fn Policy::consumer_groups(self : Policy) -> Int32 {
  self.consumers
}

///|
pub fn Policy::live_accumulators(self : Policy) -> Int32 {
  self.accumulators
}

///|
pub fn Policy::operand_stages(self : Policy) -> Int32 {
  self.stages
}

///|
pub fn Policy::transfer_tiles(self : Policy) -> Int32 {
  self.tiles
}

///|
pub fn Policy::fragment_stages(self : Policy) -> Int32 {
  self.fragments
}

///|
pub fn Policy::row_tiles(self : Policy) -> Int32 {
  self.row_tiles
}

///|
pub fn Policy::head_tiles(self : Policy) -> Int32 {
  self.head_tiles
}

///|
#derive(Eq, Debug)
pub struct Scope {
  priv device : String
  priv toolchain : String
  priv shape : String
  priv program : String
}

///|
pub extend Scope with Eq::{equal, not_equal}

///|
pub extend Scope with @debug.Debug::{to_repr}

///|
/// Exact offline identity: the caller includes dtype/layout/shape and the
/// compiler/source revision in shape/program. No parsing of hardware identity.
pub fn Scope::new(
  device~ : String,
  toolchain~ : String,
  shape~ : String,
  program~ : String,
) -> Scope? {
  guard valid_label(device) &&
    valid_label(toolchain) &&
    valid_label(shape) &&
    valid_label(program) else {
    return None
  }
  Some({ device, toolchain, shape, program, })
}

///|
pub fn Scope::identity(self : Scope) -> (String, String, String, String) {
  (self.device, self.toolchain, self.shape, self.program)
}

///|
fn valid_label(value : String) -> Bool {
  value.length() > 0 &&
  value.length() <= 1024 &&
  value.iter().all(c => c != '\n' && c != '\r' && c != '\t')
}

///|
/// The backend owns hardware/launch limits. None means the caller deliberately
/// does not impose that resource constraint; it is not an invented measurement.
#derive(Eq, Debug)
pub struct ResourceBudget {
  priv threads : Int32
  priv shared : Int64
  priv registers : Int32?
  priv residency : Int32?
  priv machine_limits : MachineWork?
}

///|
pub extend ResourceBudget with Eq::{equal, not_equal}

///|
pub extend ResourceBudget with @debug.Debug::{to_repr}

///|
pub fn ResourceBudget::new(
  max_threads~ : Int32,
  max_shared_bytes~ : Int64,
  max_registers_per_thread~ : Int32?,
  min_resident_groups~ : Int32?,
  machine_limits~ : MachineWork? = None,
) -> ResourceBudget? {
  guard max_threads > 0 && max_shared_bytes >= 0L else { return None }
  if max_registers_per_thread is Some(n) && n <= 0 {
    return None
  }
  if min_resident_groups is Some(n) && n <= 0 {
    return None
  }
  Some({
    threads: max_threads,
    shared: max_shared_bytes,
    registers: max_registers_per_thread,
    residency: min_resident_groups,
    machine_limits,
  })
}

///|
/// Offline target limits may narrow, never relax, backend launch constraints.
pub fn ResourceBudget::intersect(
  self : ResourceBudget,
  other : ResourceBudget,
) -> ResourceBudget {
  {
    machine_limits: match (self.machine_limits, other.machine_limits) {
      (Some(a), Some(b)) => Some(a.intersect(b))
      (Some(a), None) | (None, Some(a)) => Some(a)
      _ => None
    },
    threads: Int32::min(self.threads, other.threads),
    shared: Int64::min(self.shared, other.shared),
    registers: match (self.registers, other.registers) {
      (Some(a), Some(b)) => Some(Int32::min(a, b))
      (Some(a), None) | (None, Some(a)) => Some(a)
      _ => None
    },
    residency: match (self.residency, other.residency) {
      (Some(a), Some(b)) => Some(Int32::max(a, b))
      (Some(a), None) | (None, Some(a)) => Some(a)
      _ => None
    },
  }
}

///|
pub fn ResourceBudget::max_shared_bytes(self : ResourceBudget) -> Int64 {
  self.shared
}

///|
#derive(Eq, Debug)
pub struct Candidate {
  priv policy : Policy
  priv artifact : String
  priv threads : Int32
  priv shared : Int64
  priv registers : Int32?
  priv residency : Int32?
}

///|
pub extend Candidate with Eq::{equal, not_equal}

///|
pub extend Candidate with @debug.Debug::{to_repr}

///|
/// Resource values here are conservative compilation bounds, not runtime
/// measurements. Unknown register/residency bounds cannot satisfy a constraint.
pub fn Candidate::new(
  policy : Policy,
  artifact~ : String,
  threads~ : Int32,
  shared_bytes~ : Int64,
  registers_per_thread~ : Int32?,
  resident_groups~ : Int32?,
) -> Candidate? {
  guard valid_label(artifact) && threads > 0 && shared_bytes >= 0L else {
    return None
  }
  if registers_per_thread is Some(n) && n <= 0 {
    return None
  }
  if resident_groups is Some(n) && n <= 0 {
    return None
  }
  Some({
    policy,
    artifact,
    threads,
    shared: shared_bytes,
    registers: registers_per_thread,
    residency: resident_groups,
  })
}

///|
#derive(Eq, Debug)
pub struct Observation {
  priv scope : Scope
  priv policy_id : String
  priv artifact : String
  priv latency : Int64
  priv samples : Int32
  priv registers : Int32
  priv residency : Int32
  priv machine_work : MachineWork?
}

///|
pub extend Observation with Eq::{equal, not_equal}

///|
pub extend Observation with @debug.Debug::{to_repr}

///|
pub fn Observation::new(
  scope : Scope,
  policy_id~ : String,
  artifact~ : String,
  latency_ns~ : Int64,
  samples~ : Int32,
  registers_per_thread~ : Int32,
  resident_groups~ : Int32,
  machine_work~ : MachineWork? = None,
) -> Observation? {
  guard valid_label(policy_id) &&
    valid_label(artifact) &&
    latency_ns > 0L &&
    samples >= 3 &&
    registers_per_thread > 0 &&
    resident_groups > 0 else {
    return None
  }
  Some({
    scope,
    policy_id,
    artifact,
    latency: latency_ns,
    samples,
    registers: registers_per_thread,
    residency: resident_groups,
    machine_work,
  })
}

///|
#derive(Eq, Debug)
pub(all) enum SelectionOrigin {
  Measured(latency_ns~ : Int64, samples~ : Int32)
  UnmeasuredPreferred
  UnmeasuredEligible
}

///|
pub extend SelectionOrigin with Eq::{equal, not_equal}

///|
pub extend SelectionOrigin with @debug.Debug::{to_repr}

///|
#derive(Eq, Debug)
pub struct Selection {
  priv candidate : Candidate
  priv origin : SelectionOrigin
}

///|
pub extend Selection with Eq::{equal, not_equal}

///|
pub extend Selection with @debug.Debug::{to_repr}

///|
pub fn Selection::policy(self : Selection) -> Policy {
  self.candidate.policy
}

///|
pub fn Observation::identity(self : Observation) -> (String, String) {
  (self.policy_id, self.artifact)
}

///|
pub fn Selection::origin(self : Selection) -> SelectionOrigin {
  self.origin
}

///|
pub fn Selection::artifact(self : Selection) -> String {
  self.candidate.artifact
}
