///|
/// A selection consumer determines what information must survive the shard
/// boundary. Greedy candidates are insufficient for temperature/top-k/top-p.
/// FullLogits preserves every model logit and leaves sampling outside the model.
#derive(Debug, Eq)
pub(all) enum VocabularyPublication {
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
pub fn VocabularyShard::publication(self : Self) -> VocabularyPublication {
  self.publication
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
    GreedyCandidates => self.candidate_width()
    PackedBf16Logits => self.outputs * ((self.padded_columns() + 1) / 2)
    FullLogits => self.outputs * self.padded_columns()
  }
}

///|
pub fn VocabularyShard::dense_logits_bytes(self : Self) -> Int64 {
  match self.publication {
    GreedyCandidates => 0L
    PackedBf16Logits | FullLogits =>
      self.outputs.to_int64() * self.vocabulary.to_int64() * 4L
  }
}
