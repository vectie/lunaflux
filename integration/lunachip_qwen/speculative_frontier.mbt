///|
pub(all) suberror SpeculationError {
  InvalidConfiguration
  InvalidProposal
  InvalidCompletion
  NoWindow
}

///|
/// Greedy publication boundary for up to two draft candidates. The caller has already
/// prefetched prompt positions 0..<prompt.length()-1 into append-only KV.
/// Only begin/commit/abort mutate this preallocated state; an uncommitted
/// suffix must be overwritten before it is read by another window.
/// This does not authorize reuse after DDR loss, reset or a device identity
/// change. Those events require external device recovery and prompt replay.
pub struct SpeculativeFrontier {
  priv history : FixedArray[Int32]
  priv prompt_size : Int32
  priv limit : Int32
  priv mut length : Int32
  priv mut committed_kv : Int32
  priv mut epoch : UInt64
  priv mut active : Bool
  priv mut proposal : Int32?
  priv mut second_proposal : Int32?
  priv mut stopped : Bool
}

///|
pub fn SpeculativeFrontier::new(
  prompt : ArrayView[Int32],
  generation : Int32,
  context : Int32,
) -> Self raise SpeculationError {
  if prompt.is_empty() ||
    generation < 1 ||
    generation > 64 ||
    context < 1 ||
    context > 64 ||
    context < prompt.length() + generation ||
    prompt.iter().any(x => x < 0 || x >= 151936) {
    raise InvalidConfiguration
  }
  let history = FixedArray::make(context, 0)
  for i, x in prompt {
    history[i] = x
  }
  {
    history,
    prompt_size: prompt.length(),
    limit: generation,
    length: prompt.length(),
    committed_kv: prompt.length() - 1,
    epoch: 0UL,
    active: false,
    proposal: None,
    second_proposal: None,
    stopped: false,
  }
}

///|
pub fn SpeculativeFrontier::position(self : Self) -> Int32 {
  self.length - 1
}

///|
pub fn SpeculativeFrontier::seed(self : Self) -> Int32 {
  self.history[self.length - 1]
}

///|
pub fn SpeculativeFrontier::generated(self : Self) -> Int32 {
  self.length - self.prompt_size
}

///|
pub fn SpeculativeFrontier::remaining(self : Self) -> Int32 {
  self.limit - self.generated()
}

///|
pub fn SpeculativeFrontier::committed_kv_end(self : Self) -> Int32 {
  self.committed_kv
}

///|
pub fn SpeculativeFrontier::done(self : Self) -> Bool {
  self.stopped
}

///|
pub fn SpeculativeFrontier::tokens(self : Self) -> ArrayView[Int32] {
  self.history[:self.length]
}

///|
pub fn SpeculativeFrontier::begin(
  self : Self,
  proposal : Int32?,
) -> UInt64 raise SpeculationError {
  self.open_window(proposal, None)
}

///|
/// Reserve a three-position verification window. Neither draft is committed.
pub fn SpeculativeFrontier::begin_triple(
  self : Self,
  first : Int32,
  second : Int32,
) -> UInt64 raise SpeculationError {
  self.open_window(Some(first), Some(second))
}

///|
fn SpeculativeFrontier::open_window(
  self : Self,
  proposal : Int32?,
  second : Int32?,
) -> UInt64 raise SpeculationError {
  if self.active || self.stopped || self.epoch == 0xffffffffffffffffUL {
    raise NoWindow
  }
  if proposal is Some(id) && (id < 0 || id >= 151936 || self.remaining() < 2) {
    raise InvalidProposal
  }
  if second is Some(id) &&
    (proposal is None || id < 0 || id >= 151936 || self.remaining() < 3) {
    raise InvalidProposal
  }
  self.epoch += 1UL
  self.active = true
  self.proposal = proposal
  self.second_proposal = second
  self.epoch
}

///|
/// Publish only target-verified greedy tokens. Even a rejected proposal must
/// have a complete target second result; device completion gates that premise.
pub fn SpeculativeFrontier::commit(
  self : Self,
  epoch : UInt64,
  target0 : Int32,
  target1 : Int32?,
) -> Int32 raise SpeculationError {
  self.publish(epoch, target0, target1, None)
}

///|
/// Validate even discarded results before publishing any token. A rejected
/// draft contributes its target correction, then invalidates the entire suffix.
pub fn SpeculativeFrontier::commit_triple(
  self : Self,
  epoch : UInt64,
  target0 : Int32,
  target1 : Int32,
  target2 : Int32,
) -> Int32 raise SpeculationError {
  self.publish(epoch, target0, Some(target1), Some(target2))
}

///|
fn SpeculativeFrontier::publish(
  self : Self,
  epoch : UInt64,
  target0 : Int32,
  target1 : Int32?,
  target2 : Int32?,
) -> Int32 raise SpeculationError {
  if !self.active || epoch != self.epoch {
    raise NoWindow
  }
  if target0 < 0 ||
    target0 >= 151936 ||
    (self.proposal is Some(_) && target1 is None) ||
    (self.proposal is None && target1 is Some(_)) ||
    (target1 is Some(id) && (id < 0 || id >= 151936)) ||
    (self.second_proposal is Some(_) && target2 is None) ||
    (self.second_proposal is None && target2 is Some(_)) ||
    (target2 is Some(id) && (id < 0 || id >= 151936)) {
    raise InvalidCompletion
  }
  let position = self.position()
  self.history[self.length] = target0
  self.length += 1
  fn eos(token : Int32) -> Bool {
    token == 151643 || token == 151645
  }
  if self.proposal == Some(target0) && !eos(target0) && target1 is Some(next) {
    self.history[self.length] = next
    self.length += 1
    if self.second_proposal == Some(next) &&
      !eos(next) &&
      target2 is Some(bonus) {
      self.history[self.length] = bonus
      self.length += 1
    }
  }
  let count = self.position() - position
  self.committed_kv = self.position()
  self.stopped = eos(self.seed()) || self.remaining() == 0
  self.active = false
  self.proposal = None
  self.second_proposal = None
  count
}

///|
/// Logical cancellation does not publish partially written future KV. The
/// caller must quiesce/recover the device before starting another window.
pub fn SpeculativeFrontier::abort(
  self : Self,
  epoch : UInt64,
) -> Unit raise SpeculationError {
  if !self.active || epoch != self.epoch {
    raise NoWindow
  }
  self.active = false
  self.proposal = None
  self.second_proposal = None
}
