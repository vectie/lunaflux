///|
/// Optional single-pass STORE opportunity, computed at preparation only.
/// Counts describe eligibility, not admission of a hardware capability.
#derive(Eq)
pub struct StorePassPlan {
  burst_count : Int64
  fill_words : Int64
  replay_words : Int64
  scalar_words : Int64
}

///|
fn StorePassPlan::empty() -> Self {
  { burst_count: 0L, fill_words: 0L, replay_words: 0L, scalar_words: 0L, }
}

///|
fn StorePassPlan::plus(self : Self, other : Self) -> Self {
  {
    burst_count: self.burst_count + other.burst_count,
    fill_words: self.fill_words + other.fill_words,
    replay_words: self.replay_words + other.replay_words,
    scalar_words: self.scalar_words + other.scalar_words,
  }
}

///|
fn Instruction::store_pass_plan(self : Self) -> StorePassPlan {
  let w = self.words
  if w[0] != 15U {
    return StorePassPlan::empty()
  }
  let words = w[4].to_int64()
  let prefix = ((256U - w[8] % 256U) % 256U / 4U).to_int64().min(words)
  let bursts = (words - prefix) / 64L
  {
    burst_count: bursts,
    fill_words: bursts * 64L,
    replay_words: bursts * 64L,
    scalar_words: words - bursts * 64L,
  }
}

///|
pub fn PreparedProgram::store_pass_plan(self : Self) -> StorePassPlan {
  self.store_plan
}

///|
pub fn StorePassPlan::to_json(self : Self) -> Json {
  {
    "burst_count": self.burst_count,
    "fill_words": self.fill_words,
    "replay_words": self.replay_words,
    "scalar_words": self.scalar_words,
    "scope": "Preparation-time eligible 256-byte STORE bursts. Single-pass observer removes replay words and their priming edge; initial fill and acknowledged DDR writes remain. No measured speed or hardware admission claim.",
  }
}
