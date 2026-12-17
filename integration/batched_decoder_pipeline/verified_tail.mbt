///|
/// Only the target sampler can fill this cache. A single active request is
/// admitted in verification mode, with one scheduler receipt per token.
priv struct VerifiedTail {
  page_rows : Int32
  mut id : UInt64
  mut generation : UInt64
  mut position : Int32
  mut sample : Int32
  mut seed : UInt64
  mut mode : Int32
  mut temperature : Double
  mut top_p : Double
  mut top_k : Int32
  mut has_p : Bool
  mut has_k : Bool
  mut page : Int32
  mut page_generation : Int32
  mut cursor : Int32
  mut remaining : Int32
}

///|
fn VerifiedTail::new(page_rows : Int32) -> Self {
  {
    page_rows,
    id: 0UL,
    generation: 0UL,
    position: 0,
    sample: 0,
    seed: 0UL,
    mode: 0,
    temperature: 0.0,
    top_p: 0.0,
    top_k: 0,
    has_p: false,
    has_k: false,
    page: 0,
    page_generation: 0,
    cursor: 0,
    remaining: 0,
  }
}

///|
fn VerifiedTail::bind(
  self : Self,
  plan : @wire.ValidatedPlanFrame,
  count : Int32,
) -> Unit raise {
  let row = plan.decode_row(0)
  self.id = row.request_id_value()
  self.generation = row.request_generation_value()
  self.position = row.sequence_token_position()
  self.sample = row.sample_index()
  self.seed = row.sampling_seed_value()
  self.mode = row.sampling_mode_value()
  self.temperature = row.sampling_temperature()
  self.top_k = row.sampling_top_k_value()
  self.top_p = row.sampling_top_p_value()
  self.has_k = row.sampling_has_top_k()
  self.has_p = row.sampling_has_top_p()
  guard self.page_rows > 0 &&
    row.sequence_token_position() / self.page_rows < row.page_length() else {
    raise @frame.BatchFrameError::InvalidPages
  }
  let last = row.page_start() + row.sequence_token_position() / self.page_rows
  self.page = plan.page_index_at(last)
  self.page_generation = plan.page_generation_at(last)
  self.cursor = 1
  self.remaining = count
}

///|
fn VerifiedTail::deliver(
  self : Self,
  plan : @wire.ValidatedPlanFrame,
  samples : Array[Int32],
) -> Unit raise {
  guard plan.decode_count() == 1 &&
    plan.prefill_count() == 0 &&
    self.remaining > 0 &&
    self.cursor < samples.length() else {
    raise @frame.BatchFrameError::InvalidPosition
  }
  let row = plan.decode_row(0)
  guard self.page_rows > 0 &&
    row.sequence_token_position() / self.page_rows < row.page_length() else {
    raise @frame.BatchFrameError::InvalidPages
  }
  let last = row.page_start() + row.sequence_token_position() / self.page_rows
  guard self.id == row.request_id_value() &&
    self.generation == row.request_generation_value() &&
    self.position + self.cursor == row.sequence_token_position() &&
    (self.mode == 0 || self.sample + self.cursor == row.sample_index()) &&
    self.mode == row.sampling_mode_value() &&
    self.seed == row.sampling_seed_value() &&
    self.temperature == row.sampling_temperature() &&
    self.top_k == row.sampling_top_k_value() &&
    self.top_p == row.sampling_top_p_value() &&
    self.has_p == row.sampling_has_top_p() &&
    self.has_k == row.sampling_has_top_k() &&
    self.page == plan.page_index_at(last) &&
    self.page_generation == plan.page_generation_at(last) &&
    plan.token_at(0) == samples[0] else {
    raise @frame.BatchFrameError::GenerationMismatch
  }
  samples[0] = samples[self.cursor]
  self.cursor += 1
  self.remaining -= 1
}
