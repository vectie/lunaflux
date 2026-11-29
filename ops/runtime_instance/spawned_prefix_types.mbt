///|
/// Fail-closed stages for the owner-retained two-request prefix qualification.
#derive(Debug, Eq)
pub enum RuntimeSpawnedPrefixValidationRule {
  SpawnedPrefixContract
  SpawnedPrefixOwner
  SpawnedPrefixIngress
  SpawnedPrefixRejected
  SpawnedPrefixEvent
  SpawnedPrefixPlan
  SpawnedPrefixUsage
  SpawnedPrefixTelemetry
  SpawnedPrefixCleanup
}

///|
pub fn RuntimeSpawnedPrefixValidationRule::code(
  self : RuntimeSpawnedPrefixValidationRule,
) -> String {
  match self {
    SpawnedPrefixContract => "contract"
    SpawnedPrefixOwner => "owner"
    SpawnedPrefixIngress => "ingress"
    SpawnedPrefixRejected => "rejected"
    SpawnedPrefixEvent => "event"
    SpawnedPrefixPlan => "plan"
    SpawnedPrefixUsage => "usage"
    SpawnedPrefixTelemetry => "telemetry"
    SpawnedPrefixCleanup => "cleanup"
  }
}

///|
#derive(Debug, Eq)
pub suberror RuntimeSpawnedPrefixValidationError {
  RuntimeSpawnedPrefixValidationFailed(RuntimeSpawnedPrefixValidationRule)
}

///|
/// Exact two-request qualification input. The first prompt must fill complete
/// pages and the second adds one private-tail token. Both encoded frames are
/// copied so caller mutation cannot substitute request identity or cache scope.
pub struct RuntimeSpawnedPrefixValidationContract {
  priv first_frame : FixedArray[Byte]
  priv second_frame : FixedArray[Byte]
  priv expected_model : @spec.ModelIdentity
  priv expected_first_token : Int32
  priv expected_second_token : Int32
  priv first_input_tokens : Int32
  priv second_input_tokens : Int32
  priv expected_reused_tokens : Int32
  priv context_ceiling : Int32
  priv tokens_per_page : Int32
  priv turn_limit : Int32
}

///|
/// Opaque scalar evidence returned only after both requests, stream epochs,
/// service, worker, device resources, and the runtime owner have closed.
pub struct RuntimeSpawnedPrefixValidationResult {
  priv first_token : Int32
  priv second_token : Int32
  priv first_terminal_plan_sequence : UInt64
  priv second_terminal_plan_sequence : UInt64
  priv prefix_lookups : UInt64
  priv prefix_hits : UInt64
  priv prefix_misses : UInt64
  priv prefix_publications : UInt64
  priv reused_tokens : UInt64
  priv retained_prefix_pages : Int32
  priv initial_kv_pages_free : Int32
  priv kv_pages_free : Int32
}

///|
fn spawned_prefix_error(
  rule : RuntimeSpawnedPrefixValidationRule,
) -> RuntimeSpawnedPrefixValidationError {
  RuntimeSpawnedPrefixValidationFailed(rule)
}

///|
fn copy_spawned_prefix_frame(source : FixedArray[Byte]) -> FixedArray[Byte] {
  FixedArray::makei(source.length(), index => source[index])
}

///|
pub fn RuntimeSpawnedPrefixValidationContract::new(
  first_frame : FixedArray[Byte],
  second_frame : FixedArray[Byte],
  expected_model : @spec.ModelIdentity,
  expected_first_token : Int32,
  expected_second_token : Int32,
  first_input_tokens : Int32,
  second_input_tokens : Int32,
  expected_reused_tokens : Int32,
  context_ceiling : Int32,
  tokens_per_page : Int32,
  turn_limit : Int32,
) -> RuntimeSpawnedPrefixValidationContract raise RuntimeSpawnedPrefixValidationError {
  let valid = first_frame.length() > 0 &&
    first_frame.length() <= 1048576 &&
    second_frame.length() > 0 &&
    second_frame.length() <= 1048576 &&
    expected_first_token >= 0 &&
    expected_second_token >= 0 &&
    first_input_tokens > 0 &&
    tokens_per_page > 0 &&
    first_input_tokens % tokens_per_page == 0 &&
    second_input_tokens == first_input_tokens + 1 &&
    expected_reused_tokens == first_input_tokens &&
    context_ceiling >= second_input_tokens + 1 &&
    context_ceiling <= 1048576 &&
    turn_limit > 0 &&
    turn_limit <= 1048576
  if !valid {
    raise spawned_prefix_error(SpawnedPrefixContract)
  }
  {
    first_frame: copy_spawned_prefix_frame(first_frame),
    second_frame: copy_spawned_prefix_frame(second_frame),
    expected_model,
    expected_first_token,
    expected_second_token,
    first_input_tokens,
    second_input_tokens,
    expected_reused_tokens,
    context_ceiling,
    tokens_per_page,
    turn_limit,
  }
}

///|
pub fn RuntimeSpawnedPrefixValidationResult::first_token(
  self : RuntimeSpawnedPrefixValidationResult,
) -> Int32 {
  self.first_token
}

///|
pub fn RuntimeSpawnedPrefixValidationResult::second_token(
  self : RuntimeSpawnedPrefixValidationResult,
) -> Int32 {
  self.second_token
}

///|
pub fn RuntimeSpawnedPrefixValidationResult::first_terminal_plan_sequence(
  self : RuntimeSpawnedPrefixValidationResult,
) -> UInt64 {
  self.first_terminal_plan_sequence
}

///|
pub fn RuntimeSpawnedPrefixValidationResult::second_terminal_plan_sequence(
  self : RuntimeSpawnedPrefixValidationResult,
) -> UInt64 {
  self.second_terminal_plan_sequence
}

///|
pub fn RuntimeSpawnedPrefixValidationResult::prefix_lookups(
  self : RuntimeSpawnedPrefixValidationResult,
) -> UInt64 {
  self.prefix_lookups
}

///|
pub fn RuntimeSpawnedPrefixValidationResult::prefix_hits(
  self : RuntimeSpawnedPrefixValidationResult,
) -> UInt64 {
  self.prefix_hits
}

///|
pub fn RuntimeSpawnedPrefixValidationResult::prefix_misses(
  self : RuntimeSpawnedPrefixValidationResult,
) -> UInt64 {
  self.prefix_misses
}

///|
pub fn RuntimeSpawnedPrefixValidationResult::prefix_publications(
  self : RuntimeSpawnedPrefixValidationResult,
) -> UInt64 {
  self.prefix_publications
}

///|
pub fn RuntimeSpawnedPrefixValidationResult::reused_tokens(
  self : RuntimeSpawnedPrefixValidationResult,
) -> UInt64 {
  self.reused_tokens
}

///|
pub fn RuntimeSpawnedPrefixValidationResult::retained_prefix_pages(
  self : RuntimeSpawnedPrefixValidationResult,
) -> Int32 {
  self.retained_prefix_pages
}

///|
pub fn RuntimeSpawnedPrefixValidationResult::initial_kv_pages_free(
  self : RuntimeSpawnedPrefixValidationResult,
) -> Int32 {
  self.initial_kv_pages_free
}

///|
pub fn RuntimeSpawnedPrefixValidationResult::kv_pages_free(
  self : RuntimeSpawnedPrefixValidationResult,
) -> Int32 {
  self.kv_pages_free
}
