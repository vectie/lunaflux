///|
/// A selection consumer determines what information must survive the shard
/// boundary. Greedy candidates are insufficient for temperature/top-k/top-p.
/// FullLogits preserves every model logit and leaves sampling outside the model.
/// Elided omits vocabulary projection and cross-rank gather entirely (e.g., for
/// non-emitting prefill chunks where ContiguousPrefillPlan::produces_token is false).
#derive(Debug, Eq)
pub(all) enum VocabularyPublication {
  Elided
  GreedyCandidates
  FullLogits
  // Two already rounded values per 32-bit gather word.
  PackedBf16Logits
}

///|
pub extend VocabularyPublication with @debug.Debug::{to_repr}

///|
pub extend VocabularyPublication with Eq::{equal, not_equal}

///|
pub fn VocabularyPublication::publishes_logits(self : Self) -> Bool {
  match self {
    FullLogits | PackedBf16Logits => true
    Elided | GreedyCandidates => false
  }
}

///|
pub fn VocabularyShard::publication(self : Self) -> VocabularyPublication {
  self.publication
}

///|
pub fn VocabularyShard::emits_vocabulary(self : Self) -> Bool {
  self.publication != Elided
}

///|
/// Return a shard configured for a prefill chunk: elides vocabulary transfer
/// when the chunk does not produce a sampled token.
pub fn VocabularyShard::for_prefill_chunk(
  self : Self,
  produces_token : Bool,
) -> Self {
  if produces_token {
    self
  } else {
    { ..self, publication: Elided, }
  }
}

///|
/// Collective slots are equal width even for an uneven vocabulary partition.
/// Padding is transport-only, never a token or an input to a sampler.
pub fn VocabularyShard::padded_columns(self : Self) -> Int32 {
  (self.vocabulary - 1) / self.world + 1
}

///|
pub fn VocabularyShard::transfer_width(self : Self) -> Int32 {
  match self.publication {
    Elided => 0
    GreedyCandidates => self.candidate_width()
    PackedBf16Logits => self.outputs * ((self.padded_columns() + 1) / 2)
    FullLogits => self.outputs * self.padded_columns()
  }
}

///|
pub fn VocabularyShard::dense_logits_bytes(self : Self) -> Int64 {
  match self.publication {
    Elided | GreedyCandidates => 0L
    PackedBf16Logits | FullLogits =>
      self.outputs.to_int64() * self.vocabulary.to_int64() * 4L
  }
}
